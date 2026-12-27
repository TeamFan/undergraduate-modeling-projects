"""Supply, inventory and transport invariants for the contest data."""
from itertools import combinations,product
from math import comb
import unittest

import numpy as np
from openpyxl import load_workbook

from contracts import Scenarios,candidates,quantity,transport,whole_fit
from deliveries import ALPHA,D,LIMIT,PRICE,RES,WEEKS,crps,data,fit,isotonic,response
from feedback import grid,plans,simulate,train
from schedules import lower_bound
from service import service_floor
from support import recurring


class Algebra(unittest.TestCase):
    def test_simultaneous_floors(self):
        # Exact probability that a single lower bound exceeds the true rate.
        n,k = 21,7
        floors = np.array([service_floor(j/n,n,k) for j in range(n+1)])
        self.assertEqual(floors[0],0.)
        self.assertAlmostEqual(floors[-1],(.05/k)**(1/n))
        self.assertTrue((np.diff(floors)>0).all())
        for p in np.linspace(0,1,51):
            tail = sum(comb(n,j)*p**j*(1-p)**(n-j) for j in np.flatnonzero(floors>p))
            self.assertLessEqual(k*tail,.05+1.e-12)

    def test_crps(self):
        x = np.array([2.,1.,0.,2.,5.])
        y = 1.2
        expected = np.mean(abs(x-y))-.5*np.mean(abs(x-x[:,None]))
        self.assertAlmostEqual(crps(x,y).item(),expected)

    def test_monotone_projection(self):
        rng = np.random.default_rng(42)
        for n in range(1,20):
            z = rng.normal(size=n)
            v = [max(min(z[i:j+1].mean() for j in range(k,n))
                     for i in range(k+1)) for k in range(n)]
            np.testing.assert_allclose(v,isotonic(z),atol=1e-12)
        path = response(np.array([1,3,3,5,8]),np.array([2,4,3,0,5]),10,2,True)
        self.assertTrue((np.diff(path,axis=0)>=-1.e-12).all())
        self.assertTrue((np.diff(path,axis=1)>=-1.e-12).all())
        self.assertTrue((path<=np.arange(11)[:,None]*1.5+1.e-12).all())

    def test_recurrence(self):
        rng = np.random.default_rng(307)
        x = rng.integers(0,30,(15,10))
        for w,l in product((1,2,3),(1,2,3)):
            choices = [np.min([x[:,i:i+w].min(1) for i in starts],axis=0)
                       for starts in combinations(range(11-w),l)
                       if all(b-a>=w for a,b in zip(starts,starts[1:]))]
            np.testing.assert_array_equal(recurring(x,w,l),np.max(choices,axis=0))

    def test_first_week_pruning(self):
        rng = np.random.default_rng(134)
        for k in (2,3,4):
            x = rng.uniform(.1*D,.65*D,(8,17))
            expected = {g for g in combinations(range(len(x)),k)
                        if np.count_nonzero(x[list(g)].sum(0)<D)<=6}
            self.assertEqual(expected,set(candidates(x,k,6)))
        self.assertEqual(quantity(np.array([7,4,1,6,3]),1),3)

    def test_whole_lot_search(self):
        rng = np.random.default_rng(1266)
        for _ in range(50):
            sizes = rng.integers(1,30,10)
            cap = int(rng.integers(5,70))
            candidate = whole_fit(dict(enumerate(sizes)),cap)
            target = min(cap,sum(sizes))
            exact = any(sum(sizes[list(g)])==target for j in range(11)
                        for g in combinations(range(10),j))
            self.assertEqual(exact,sum(sizes[candidate])==target)


class Ledger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = fit(data(),8,True)
        cls.plans = plans(cls.m)

    def test_terminal_bound(self):
        # Exhaust a two-level decision on four suppliers with common random paths.
        m = self.m
        order = m.rank[:4]
        w = Scenarios(m,43,193,0)
        miss = 5
        values = []
        for choice in product((.5,1.),repeat=len(order)):
            plan = np.zeros((len(m.ids),WEEKS),int)
            plan[order] = (m.cap[order]*choice).astype(int)[:,None]
            raw = w.totals(plan)
            demand = quantity(w.throughput(raw),miss)
            volumes = raw.mean(2).sum(1)
            values.append((demand,volumes@PRICE,volumes.sum()))
        for goal in (.6,.9):
            d = goal*max(row[0] for row in values)
            for j,objective in enumerate(("cost","volume"),1):
                bound,slope = lower_bound(m,w,order,miss,d,objective)
                best = min(row[j] for row in values if row[0]>=d)
                self.assertTrue(0<bound<=best+1.e-6)
                self.assertTrue(.95<=slope<=1.)

    def test_allocations(self):
        for x,_,_,_ in self.plans.values():
            f = transport(self.m,x)
            np.testing.assert_array_equal(f.sum(2),x)
            self.assertTrue((x<=self.m.cap[:,None]).all())
            self.assertTrue((f>=0).all())
            load = np.clip(x.sum(0)[:,None]-np.arange(8)*LIMIT,0,LIMIT)
            np.testing.assert_array_equal(f.sum(0)[:,self.m.order],load)
            self.assertEqual(len(set(x.sum(0))),WEEKS)

    def test_contest_schedules(self):
        for letter in ("A","B"):
            path = next(RES.glob(f"附件{letter} *.xlsx"))
            wb = load_workbook(path,read_only=True,data_only=True)
            try:
                self.assertEqual(len(wb.worksheets),3)
                for q,sheet in zip(("2","3","4"),wb.worksheets):
                    x = self.plans[q][0]
                    expected = x
                    if letter=="B":
                        expected = transport(self.m,x).reshape(len(x),-1)
                    n = expected.shape[1]
                    rows = sheet.iter_rows(min_row=7,max_row=409,values_only=True)
                    for sid,counts in zip(self.m.ids,expected):
                        line = next(rows)
                        self.assertEqual(line[0],sid)
                        self.assertEqual([v or 0 for v in line[1:1+n]],counts.tolist())
                        if letter=="B":
                            self.assertEqual(line[1+n],counts.sum())
                    self.assertEqual(list(next(rows)[1:1+n]),expected.sum(0).tolist())
            finally:
                wb.close()

    def test_material_receipts(self):
        m = self.m
        w = Scenarios(m,3,180,0)
        x = self.plans['4'][0]
        raw = np.repeat(np.array([x[m.mat==b].sum(0) for b in range(3)])[:,:,None],3,2)
        f = transport(m,x)[:,:,m.order]
        net = (x/ALPHA[m.mat,None]).sum(0)[:,None]-np.einsum(
            'itk,kts,i->ts',f,w.loss,1/ALPHA[m.mat])
        np.testing.assert_allclose(w.net(raw),net)

    def test_feedback_replay(self):
        _,order,d,_ = self.plans['2']
        r,pred = grid(self.m,order,d)
        for law,block in ((1,0),(0,4)):
            w = Scenarios(self.m,24,772,law,block)
            policy = train(w,r,pred,d,[.15])[0]
            raw = simulate(w,r,pred,d,.15)
            self.assertEqual(policy[0],(w.throughput(raw)<d-1e-7).sum())
            np.testing.assert_allclose(policy[1:],(PRICE@raw.mean(2).sum(1),raw.mean(2).sum()))


if __name__=='__main__':
    unittest.main()
