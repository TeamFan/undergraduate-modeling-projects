"""Exhaustive comparisons on small spherical instances, including distance ties."""
from itertools import combinations, permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from exact import Engine, Instance, compile_engine, pareto, score
from location import order_bound, sequences
from model import distance_matrix


def brute(instance, limit=2000, capacity=12000, wait=0., horizon=np.inf):
    n = len(instance.q)
    plans = []
    for order in permutations(range(n)):
        for k in range(1, min(n, instance.fleet)+1):
            for cuts in combinations(range(1, n), k-1):
                ends = (0,) + cuts + (n,)
                paths = [order[i:j] for i, j in zip(ends, ends[1:])]
                if sorted(r[0] for r in paths) != [r[0] for r in paths]:
                    continue
                d, loss, slack = 0., 0., np.inf
                for path in paths:
                    if sum(instance.q[j] for j in path) > capacity:
                        break
                    dist = np.cumsum([instance.d[i,j] for i,j in zip((-1,)+path, path+(-1,))])
                    if dist[-1] > limit:
                        break
                    if dist[-2]+(len(path)-1)*wait>horizon+1e-8:
                        break
                    if len(path)>1:
                        slack = min(slack, (horizon-dist[-2])/(len(path)-1))
                    d += dist[-1]
                    for stops,(x,j) in enumerate(zip(dist, path)):
                        x += stops*wait
                        rate = .12*(x/1275.)**instance.p
                        loss += instance.q[j]*(min(rate, .12) if instance.plateau else rate)
                else:
                    plans.append((d,loss,k,slack))
    return plans


class TestRouting(unittest.TestCase):
    def test_location_bound(self):
        cities = pd.DataFrame(dict(
            name_en=list("ABCD"), lon=[104., 104.8, 104.4, 104.7],
            lat=[30., 30.1, 30.3, 30.5], demand=[600., 800., 700., 500.]))
        plans = [dict(site="A", routes=[["B", "C"], ["D"]]),
                 dict(site="A", routes=[["D"], ["B", "C"]])]
        orders = sequences(list(cities.name_en), plans)
        self.assertEqual(len(orders), 6)
        site = [104.2, 30.2]
        distances = distance_matrix(site, cities)[1:, 1:]
        start = dict(distance_km=150., loss_kg=2.)
        finish = dict(distance_km=400., loss_kg=.01)
        for paths in orders:
            self.assertEqual(sorted(i for t in paths for i in t), list(range(4)))
            # The bound applies also to orders containing a one-stop flight.
            value = order_bound(cities, distances, paths, site, 1., start, finish)
            self.assertGreater(value, 0.)
            for lon in [104.2, 104.4, 104.6]:
                for lat in [30.05, 30.2, 30.45]:
                    instance = Instance(cities, [lon, lat])
                    plan, _ = instance.evaluate([list(t) for t in paths])
                    self.assertLessEqual(value, score(plan, start, finish) + 1.e-10)

    def test_delivery_window(self):
        with TemporaryDirectory() as tmp:
            engine = Path(tmp)/"routes"
            compile_engine(engine)
            rng = np.random.default_rng(2006)
            for sample in range(24):
                n = 4+sample % 3
                cities = pd.DataFrame(dict(lon=rng.uniform(100,108,n), lat=rng.uniform(26,34,n),
                                           demand=rng.integers(2,10,n)*100, name_en=list("abcdef")[:n]))
                g = Instance(cities,[104.,30.],fleet=3)
                window = 1275.
                ref = brute(g,horizon=window)
                cap = np.quantile([r[0] for r in ref],.1)
                best = max(r[3] for r in ref if r[0]<=cap+1e-8)
                with Engine(engine,g) as solver:
                    self.assertIsNone(solver.solve(f"slack 1 {window}"))
                    p = solver.solve(f"slack {cap} {window}")
                    self.assertAlmostEqual(p["stop_min"]*255/60,best)
                    wait = best*.8
                    subset = brute(g,wait=wait,horizon=window)
                    goal = min(r[1] for r in subset if r[0]<=cap+1e-8)
                    p = solver.solve(f"timed {cap} 6000 {wait} {window}")
                    self.assertAlmostEqual(p["loss_kg"],goal)

    def test_frontiers(self):
        with TemporaryDirectory() as tmp:
            engine = Path(tmp) / "routes"
            compile_engine(engine)
            rng = np.random.default_rng(2004)
            for sample in range(36):
                n = 4 + sample % 3
                cities = pd.DataFrame(dict(lon=rng.uniform(100,108,n), lat=rng.uniform(26,34,n),
                                           demand=rng.integers(2,10,n)*100, name_en=list("abcdef")[:n]))
                g = Instance(cities, [104.,30.], exponent=(3,2,4)[sample//3%3],
                             plateau=sample >= 24)
                ref = brute(g)
                reduced = brute(g, 1450, 1500)
                with Engine(engine, g) as solver:
                    d = solver.solve("distance")
                    self.assertAlmostEqual(min(p[0] for p in ref), d["distance_km"])
                    for k in set(p[2] for p in ref):
                        a = solver.solve(f"fleet {k} 2000 12000 20000")
                        self.assertAlmostEqual(min(p[0] for p in ref if p[2] == k), a["distance_km"])
                    b = solver.solve("fleet 0 1450 1500 20000")
                    self.assertAlmostEqual(min(p[0] for p in reduced), b["distance_km"])
                    f = solver.solve("loss 0 6000")
                    self.assertAlmostEqual(min(p[1] for p in ref), f["loss_kg"])
                    cap = np.quantile([p[0] for p in ref], .4)
                    box = pareto(solver.solve(f"box {cap} 6000"))
                    actual = [(round(p["distance_km"],6), round(p["loss_kg"],7)) for p in box]
                    expected = []
                    for x,y in sorted((round(d,6),round(l,7)) for d,l,_,_ in ref if d<=cap+1.e-8):
                        if not expected or y < expected[-1][1]:
                            expected.append((x,y))
                    self.assertEqual(expected,actual)


if __name__ == "__main__":
    unittest.main()
