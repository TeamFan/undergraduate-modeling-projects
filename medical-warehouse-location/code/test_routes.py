"""Exhaustive comparisons on small spherical instances, including distance ties."""
from itertools import combinations, permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from exact import Engine, Instance, compile_engine, pareto


def brute(instance, limit=2000, capacity=12000):
    n = len(instance.q)
    plans = []
    for order in permutations(range(n)):
        for k in range(1, n+1):
            for cuts in combinations(range(1, n), k-1):
                ends = (0,) + cuts + (n,)
                paths = [order[i:j] for i, j in zip(ends, ends[1:])]
                if sorted(r[0] for r in paths) != [r[0] for r in paths]:
                    continue
                d, loss = 0., 0.
                for path in paths:
                    if sum(instance.q[j] for j in path) > capacity:
                        break
                    dist = np.cumsum([instance.d[i,j] for i,j in zip((-1,)+path, path+(-1,))])
                    if dist[-1] > limit:
                        break
                    d += dist[-1]
                    for x,j in zip(dist, path):
                        rate = .12*(x/1275.)**instance.p
                        loss += instance.q[j]*(min(rate, .12) if instance.plateau else rate)
                else:
                    plans.append((d,loss,k))
    return plans


class TestRouting(unittest.TestCase):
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
                    for x,y in sorted((round(d,6),round(l,7)) for d,l,_ in ref if d<=cap+1.e-8):
                        if not expected or y < expected[-1][1]:
                            expected.append((x,y))
                    self.assertEqual(expected,actual)


if __name__ == "__main__":
    unittest.main()
