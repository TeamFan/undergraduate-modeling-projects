"""Medical-supply warehouse location and helicopter routing (SWPU 2023 campus contest, problem A).

All functions are deterministic given their seeds.  Distances are great-circle
distances in km; times are in minutes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

EARTH_RADIUS = 6371.0  # km
RANGE = 2000.0         # Mi-26 maximum range, km
PAYLOAD = 12000.0      # Mi-26 maximum payload, kg
SPEED = 255.0          # Mi-26 cruise speed, km/h
FLEET = 10             # helicopters available at the base

# Bounding box of Sichuan used as the GA search domain (degrees).
LON_BOUNDS = (97.35, 108.55)
LAT_BOUNDS = (26.05, 34.32)


# --------------------------------------------------------------------- data
def load_data():
    loc = pd.read_excel(DATA / "attachment1_hospital_locations.xls")
    loc.columns = ["city", "lon", "lat"]
    dem = pd.read_excel(DATA / "attachment2_monthly_demand.xls").iloc[:, :2]
    dem.columns = ["city", "demand"]
    cities = loc.merge(dem, on="city", validate="one_to_one")
    loss = pd.read_excel(DATA / "attachment3_loss_rate.xls")
    loss.columns = ["minutes", "rate"]
    return cities, loss


# --------------------------------------------------------------------- geometry
def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def total_distance(point, cities, weights=None):
    if np.ndim(point) == 2:
        point = np.asarray(point)
        d = haversine(point[:,0,None],point[:,1,None],cities.lon.to_numpy(),cities.lat.to_numpy())
        return d.sum(1) if weights is None else d @ weights
    d = haversine(point[0], point[1], cities["lon"].to_numpy(), cities["lat"].to_numpy())
    return float(d.sum() if weights is None else d @ weights)


def distance_matrix(base, cities):
    lon = np.r_[base[0], cities["lon"].to_numpy()]
    lat = np.r_[base[1], cities["lat"].to_numpy()]
    return haversine(lon[:, None], lat[:, None], lon[None, :], lat[None, :])


# --------------------------------------------------------------------- problem 1
def genetic_algorithm(f, seed, pop=100, gens=200, pc=0.5, pm=0.1, b=2.0):
    """Real-coded GA: roulette selection on 1/f,
    arithmetic crossover and Michalewicz non-uniform mutation, with elitism."""
    rng = np.random.default_rng(seed)
    lo = np.array([LON_BOUNDS[0], LAT_BOUNDS[0]])
    hi = np.array([LON_BOUNDS[1], LAT_BOUNDS[1]])
    X = lo + rng.random((pop, 2)) * (hi - lo)
    fx = f(X)
    history = [fx.min()]
    for g in range(gens):
        elite = X[fx.argmin()].copy()
        fit = 1.0 / fx
        idx = rng.choice(pop, size=pop, p=fit / fit.sum())
        X = X[idx].copy()
        for i in range(0, pop - 1, 2):
            if rng.random() < pc:
                a = rng.random()
                xa, xb = X[i].copy(), X[i + 1].copy()
                X[i], X[i + 1] = a * xb + (1 - a) * xa, a * xa + (1 - a) * xb
        r = rng.random(X.shape)
        step = 1 - r ** ((1 - g / gens) ** b)
        up = rng.random(X.shape) < 0.5
        mutate = rng.random(X.shape) < pm
        X = np.where(mutate & up, X + (hi - X) * step, X)
        X = np.where(mutate & ~up, X - (X - lo) * step, X)
        X[0] = elite
        fx = f(X)
        history.append(fx.min())
    return X[fx.argmin()], float(fx.min()), np.array(history)


def unit_bearings(point, cities):
    """East and north components toward each hospital, zero at coincidence."""
    lam, phi = np.radians(point)
    delta = np.radians(cities.lon.to_numpy()) - lam
    lat = np.radians(cities.lat.to_numpy())
    v = np.column_stack([np.cos(lat)*np.sin(delta),
                         np.cos(phi)*np.sin(lat)-np.sin(phi)*np.cos(lat)*np.cos(delta)])
    lengths = np.linalg.norm(v, axis=1)
    return v / np.where(lengths > 0, lengths, 1.)[:, None]


def tangent_gradient(point, cities, weights=None):
    """Sum of unit gradients, in east/north tangent coordinates."""
    v = unit_bearings(point, cities)
    return -v.sum(0) if weights is None else -np.asarray(weights) @ v


def vertex_condition(k, cities, weights=None):
    pts = cities[["lon","lat"]].to_numpy()
    w = None if weights is None else np.delete(weights,k)
    grad = tangent_gradient(pts[k],cities.drop(index=cities.index[k]),w)
    return float(np.linalg.norm(grad)), 1. if w is None else float(weights[k])


def weber_point(cities, weights=None):
    """Check the nonsmooth sites first, then iterate in tangent coordinates."""
    pts = cities[["lon","lat"]].to_numpy()
    for k, site in enumerate(pts):
        norm, w = vertex_condition(k,cities,weights)
        if norm <= w:
            return site, total_distance(site,cities,weights)
    w = np.ones(len(pts)) if weights is None else np.asarray(weights)
    z = np.average(pts, axis=0, weights=w)
    for _ in range(3000):
        grad = tangent_gradient(z,cities,w)
        step = -grad/(w/haversine(*z,*pts.T)).sum()
        if np.linalg.norm(step) < 1.e-9:
            return z, total_distance(z,cities,w)
        bearing = np.arctan2(*step)
        ll,lat = np.radians(z)
        delta = np.linalg.norm(step)/EARTH_RADIUS
        lat2 = np.arcsin(np.sin(lat)*np.cos(delta)+np.cos(lat)*np.sin(delta)*np.cos(bearing))
        ll2 = ll + np.arctan2(np.sin(bearing)*np.sin(delta)*np.cos(lat),
                               np.cos(delta)-np.sin(lat)*np.sin(lat2))
        z = np.degrees([ll2,lat2])
    raise RuntimeError("weighted location iteration failed to converge")


def fit_loss_curve(loss):
    """Profile out the linear coefficient before a scalar exponent search."""
    t, y = loss.minutes.to_numpy(float)/300, loss.rate.to_numpy(float)

    def fit(p):
        x = t**p
        c = (x@y)/(x@x)
        return np.linalg.norm(c*x-y), c

    lo, hi = 1., 5.
    for _ in range(75):
        a, b = (2*lo+hi)/3, (lo+2*hi)/3
        if fit(a)[0] < fit(b)[0]:
            hi = b
        else:
            lo = a
    p = (lo+hi)/2
    c = fit(p)[1]
    return float(c), float(p), float(np.max(np.abs(c*t**p-y)))


def loss_rate(minutes, c, p):
    return c * (np.asarray(minutes) / 300.0) ** p


def route_distance(D, routes):
    total = 0.0
    for r in routes:
        path = [0] + list(r) + [0]
        total += sum(D[a, b] for a, b in zip(path[:-1], path[1:]))
    return float(total)


def route_lengths(D, routes):
    return [route_distance(D, [r]) for r in routes]


def route_loss(D, routes, q, c, p):
    """Exact in-flight loss (kg) of a set of routes; goods for hospital j stay
    on board from take-off until the helicopter reaches j."""
    total = 0.0
    km_per_min = SPEED / 60.0
    for r in routes:
        u = 0.0
        prev = 0
        for j in r:
            u += D[prev, j]
            total += q[j - 1] * loss_rate(u / km_per_min, c, p)
            prev = j
    return float(total)


def direct_loss(D, q, c, p):
    """Lower bound on loss: every hospital served by its own direct flight."""
    t = D[0, 1:] / (SPEED / 60.0)
    return float(np.sum(q * loss_rate(t, c, p)))
