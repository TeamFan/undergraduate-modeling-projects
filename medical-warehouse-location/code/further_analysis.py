"""Directional slopes, population sensitivity and the savings benchmark."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import model
from model import (PAYLOAD, RANGE, genetic_algorithm, haversine, route_distance, route_loss,
                   tangent_gradient, total_distance, vertex_condition)

RES = Path(__file__).resolve().parents[1] / "results"


def destination(lon, lat, bearing, dist):
    """Point reached from (lon, lat) after `dist` km along a great circle with `bearing` (rad)."""
    lam, phi = np.radians(lon), np.radians(lat)
    delta = dist / model.EARTH_RADIUS
    phi2 = np.arcsin(np.sin(phi) * np.cos(delta) + np.cos(phi) * np.sin(delta) * np.cos(bearing))
    lam2 = lam + np.arctan2(np.sin(bearing) * np.sin(delta) * np.cos(phi), np.cos(delta) - np.sin(phi) * np.sin(phi2))
    return np.degrees(lam2), np.degrees(phi2)


# ------------------------------------------------------------------ problem 1
def q1_landscape(cities, k, base):
    f = lambda z: total_distance(z, cities)
    fstar = f(base)
    out = {}
    # Kuhn's vertex test at every hospital site
    rows = []
    for j in range(len(cities)):
        norm, w = vertex_condition(j, cities)
        rows.append({"city": cities.loc[j, "name_en"], "lon": cities.loc[j, "lon"], "lat": cities.loc[j, "lat"],
                     "resultant_norm": norm, "optimal": norm <= w, "total_km": f(cities.loc[j, ["lon", "lat"]].to_numpy(float))})
    vt = pd.DataFrame(rows).sort_values("resultant_norm")
    vt.to_csv(RES / "q1_vertex_test.csv", index=False)
    # resultant of the unit vectors of the other hospitals at Ziyang (east, north)
    others = cities.drop(index=k)
    S = tangent_gradient(base, others)
    out["resultant_east_north"] = S.tolist()
    out["resultant_norm"] = float(np.linalg.norm(S))
    out["slope_min"] = float(1 - np.linalg.norm(S))
    out["slope_max"] = float(1 + np.linalg.norm(S))
    out["cheapest_direction_bearing_deg"] = float(np.degrees(np.arctan2(-S[0], -S[1])) % 360)
    # excess total distance on circles around Ziyang
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    flat = []
    for r in [1, 2, 5, 10, 20, 50, 100]:
        ex = np.array([f(destination(base[0], base[1], t, r)) - fstar for t in th])
        flat.append({"radius_km": r, "min_excess_km": ex.min(), "max_excess_km": ex.max(),
                     "first_order_min_km": out["slope_min"] * r, "first_order_max_km": out["slope_max"] * r,
                     "bearing_of_min_deg": float(np.degrees(th[ex.argmin()]))})
    fl = pd.DataFrame(flat)
    fl.to_csv(RES / "q1_flatness.csv", index=False)
    # Directional derivative at the same site in both planar metrics.
    pts = cities[["lon", "lat"]].to_numpy(float)
    for name, scale in (("planar_degrees", [1.,1.]),
                        ("equirectangular", [np.cos(np.radians(pts[:,1].mean())),1.])):
        v = (np.delete(pts,k,axis=0) - base) * scale
        norm = np.linalg.norm((v/np.linalg.norm(v,axis=1)[:,None]).sum(0))
        assert norm <= 1
        out[name] = dict(lon=base[0], lat=base[1], resultant=norm, total_km=fstar, offset_km=0.)
    ga = []
    for pop in [50, 100, 200]:
        for pm in [0.05, 0.1, 0.2]:
            for seed in range(10):
                x, fx, _ = genetic_algorithm(f, seed, pop=pop, pm=pm)
                ga.append({"pop": pop, "pm": pm, "seed": seed, "total_km": fx, "offset_km": float(haversine(*x, *base))})
    ga = pd.DataFrame(ga)
    ga.to_csv(RES / "q1_ga_parameters.csv", index=False)
    gs = ga.groupby(["pop", "pm"]).agg(mean_offset=("offset_km", "mean"), max_offset=("offset_km", "max"),
                                       mean_excess=("total_km", lambda v: v.mean() - fstar)).reset_index()
    out["ga_parameters"] = gs.to_dict(orient="records")
    return out


def orientation_losses(D, routes, q, c, p):
    out = []
    for r in routes:
        fwd = route_loss(D, [r], q, c, p)
        bwd = route_loss(D, [r[::-1]], q, c, p)
        out.append({"forward_kg": fwd, "reverse_kg": bwd, "length_km": route_distance(D, [r])})
    return out


def savings_heuristic(D, q, nodes, rng_limit=RANGE, cap=PAYLOAD):
    """Clarke-Wright parallel savings followed by 2-opt and relocation moves."""
    routes = {j: [j] for j in nodes}
    where = {j: j for j in nodes}
    s = sorted(((D[0, i] + D[0, j] - D[i, j], i, j) for i, j in combinations(nodes, 2)), reverse=True)
    for sav, i, j in s:
        if sav <= 0:
            break
        ri, rj = where[i], where[j]
        if ri == rj:
            continue
        a, b = routes[ri], routes[rj]
        merged = None
        for x in (a, a[::-1]):
            for y in (b, b[::-1]):
                if x[-1] == i and y[0] == j or x[-1] == j and y[0] == i:
                    merged = x + y
        if merged is None:
            continue
        if sum(q[t - 1] for t in merged) > cap or route_distance(D, [merged]) > rng_limit:
            continue
        routes[ri] = merged
        del routes[rj]
        for t in merged:
            where[t] = ri
    R = [list(r) for r in routes.values()]

    def ok(r):
        return sum(q[t - 1] for t in r) <= cap and route_distance(D, [r]) <= rng_limit + 1e-9

    def two_opt(r):
        best, improved = r, True
        while improved:
            improved = False
            for i in range(len(best) - 1):
                for j in range(i + 1, len(best)):
                    cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                    if route_distance(D, [cand]) < route_distance(D, [best]) - 1e-9:
                        best, improved = cand, True
        return best

    R = [two_opt(r) for r in R]
    improved = True
    while improved:
        improved = False
        total = route_distance(D, R)
        for a in range(len(R)):
            for b in range(len(R)):
                if a == b:
                    continue
                for i, x in enumerate(R[a]):
                    for pos in range(len(R[b]) + 1):  # relocate x from route a to route b
                        na = R[a][:i] + R[a][i + 1:]
                        nb = R[b][:pos] + [x] + R[b][pos:]
                        if ok(nb):
                            new = [r for t, r in enumerate(R) if t not in (a, b)] + ([na] if na else []) + [nb]
                            if route_distance(D, new) < total - 1e-9:
                                R, improved = [two_opt(r) for r in new], True
                                break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
    return R


def comparisons(cities, base, d, plan):
    names = cities.name_en.tolist()
    q = cities.demand.to_numpy(float)
    routes = [[names.index(n)+1 for n in p] for p in plan["routes"]]
    flying = [j for j in range(1,len(q)+1) if d[0,j]>1.e-9]
    savings = savings_heuristic(d,q,flying)
    assert sorted(j for r in savings for j in r)==flying
    return dict(orientation=orientation_losses(d,routes,q,.12,3),
                savings_km=route_distance(d,savings), farthest_km=d[0,1:].max(),
                savings_routes=[[names[j-1] for j in r] for r in savings])
