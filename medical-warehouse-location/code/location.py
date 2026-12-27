"""Bounds for moving a depot while retaining given flight sequences."""
import numpy as np

from model import EARTH_RADIUS, FLEET, SPEED, distance_matrix, haversine, unit_bearings


def sequences(names, plans):
    """Complete each plan to an order visiting all hospitals, ignoring aircraft IDs."""
    def key(paths):
        return tuple(sorted(tuple(path) for path in paths))

    orders = set()
    for plan in plans:
        paths = [[names.index(stop) for stop in path] for path in plan["routes"]]
        if plan["site"] not in names:
            orders.add(key(paths))
            continue
        # Moving away from a hospital turns its ground handover into a delivery.
        hospital = names.index(plan["site"])
        for i, path in enumerate(paths):
            for j in range(len(path) + 1):
                flight = path[:j] + [hospital] + path[j:]
                orders.add(key(paths[:i] + [flight] + paths[i+1:]))
        if len(paths) < FLEET:
            orders.add(key(paths + [[hospital]]))
    return sorted(orders)


def order_bound(cities, distances, paths, site, upper, start, finish, tol=1.e-7):
    """Bound the score from below for all depot locations with this visit order."""
    xy = cities[["lon", "lat"]].to_numpy()
    q = cities.demand.to_numpy()
    endpoints = np.zeros(len(q))
    first, coefficients = [], []
    internal = 0.
    for path in paths:
        endpoints[path[0]] += 1
        endpoints[path[-1]] += 1
        first.append(path[0])
        legs = [distances[i, j] for i, j in zip(path, path[1:])]
        a = np.cumsum([0.] + legs)
        internal += a[-1]
        # A flight's loss is cubic in its first leg h, with arrival distances h + a.
        c = .12 * q[list(path)] / (5 * SPEED)**3
        coefficients.append([c @ a**3, 3*c @ a**2, 3*c @ a, c.sum()])
    c0, c1, c2, c3 = np.array(coefficients).T
    dx = finish["distance_km"] - start["distance_km"]
    dy = start["loss_kg"] - finish["loss_kg"]
    cap = start["distance_km"] + upper*dx
    z = np.array(site, dtype=float)
    lower = 0.
    for _ in range(400):
        h = haversine(*z, *xy.T)
        radius = (cap - internal + endpoints @ h) / (2*len(paths))
        if radius <= 0:
            return upper
        if h.max() + radius >= np.pi * EARTH_RADIUS / 2:
            return lower  # convexity holds on the segment only within this radius
        a = h[first]
        mass = (c0 + a*(c1 + a*(c2 + a*c3))).sum()
        x = max(0., (internal + endpoints @ h - start["distance_km"]) / dx)
        y = max(0., (mass - finish["loss_kg"]) / dy)
        score = np.hypot(x, y)
        if score == 0:
            return lower

        # Derivative weights of half the squared positive-part score.
        w = (x / dx) * endpoints
        np.add.at(w, first, (y / dy) * (c1 + a*(2*c2 + 3*a*c3)))
        direction = w @ unit_bearings(z, cities)
        slope = max(0., np.linalg.norm(direction) - w[h == 0].sum()) / score
        lower = max(lower, score - radius*slope)
        if lower >= upper - tol:
            break

        # Iterates select supporting planes. Their convergence is not required.
        if 0 < h.min() < .01:
            z = xy[h.argmin()]
        else:
            step = direction / (w / np.maximum(h, .001)).sum()
            z = z + np.degrees(step / EARTH_RADIUS) / [np.cos(np.radians(z[1])), 1.]
    return float(min(upper, lower))


def location_bounds(cities, plans, local, start, finish):
    """Compare the feasible score with the minimum bound over the ordered flights."""
    names = list(cities.name_en)
    site = [local["lon"], local["lat"]]
    orders = sequences(names, plans)
    dist = distance_matrix(site, cities)[1:, 1:]
    upper = local["score"]
    winner = tuple(sorted(tuple(names.index(v) for v in path) for path in local["routes"]))
    if winner not in orders:
        raise ValueError("Reference plan is outside the sequence family")
    lower = min(order_bound(cities, dist, paths, site, upper, start, finish) for paths in orders)
    return dict(input_plans=len(plans), distinct_orders=len(orders),
                lower_bound=lower, feasible_score=upper, gap=upper-lower)
