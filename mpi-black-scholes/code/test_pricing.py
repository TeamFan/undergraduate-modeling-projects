"""Numerical identities for the path kernels and the partition into ranks."""
from itertools import product
import unittest

import numpy as np

from bs import bs_call, estimates, geometric_asian_call, merge, moments, simulate
from conditional import Asian, centered_moments, combine, local_corrections
from streams import simulate_rank, units, work

PAR = dict(S0=50., K=52., T=1., r=.05, sigma=.30)


class Samples(unittest.TestCase):
    def test_pairs(self):
        for n,chunk,size in product([4,18,46,1502],[2,3,11,100],[1,2,3,7,11]):
            for stream in ["rank","block"]:
                jobs = [job for rank in range(size)
                        for job in work(n,True,chunk,rank,size,stream)]
                self.assertEqual(sum(count for _,count in jobs),n)
                self.assertTrue(all(k%2 == 0 and 0 < k <= chunk for _,k in jobs))
        for args in [(1,False,100),(2,True,2),(3,True,1),(5,True,100)]:
            with self.assertRaises(ValueError):
                units(*args)

    def test_fixed_blocks(self):
        for anti in [False,True]:
            def run(p):
                st = merge([simulate_rank(914,anti,37,i,p,333,"block",M=12,**PAR)
                            for i in range(p)])
                self.assertEqual(st["n"],914//(1+anti))
                return estimates(st,M=12,**PAR)
            base = run(1)
            for p in [2,3,5,8,31]:
                report = run(p)
                for choice in ("euro","asian"):
                    for key in ["plain","cv","plain_se","cv_se"]:
                        self.assertAlmostEqual(base[choice][key],report[choice][key],places=11)

    def test_unused_control(self):
        x = {key:np.zeros(10) for key in ["st","euro","geo","asian"]}
        x["asian"] = np.arange(10.)
        a = estimates(moments(x),**PAR,M=12)["asian"]
        self.assertEqual(a["cv"],a["plain"])
        self.assertEqual(a["cv_se"],a["plain_se"])

    def test_seed(self):
        a = np.random.SeedSequence(212).spawn(6)[3]
        x = simulate(np.random.default_rng(a),38,**PAR,M=12,antithetic=True)
        b = simulate_rank(228,True,100,3,6,212,"rank",M=12,**PAR)
        self.assertEqual(moments(x),b)


class Conditional(unittest.TestCase):
    def test_one_fixing(self):
        a = Asian(**PAR,M=1)
        for k in ["conditional","quadratic","cubic"]:
            v = a.draws(np.arange(-3,4)[:,None])[k]
            np.testing.assert_allclose(v,bs_call(**PAR),atol=2e-13,rtol=0)
        self.assertAlmostEqual(bs_call(**PAR),geometric_asian_call(**PAR,M=1))

    def test_two_fixings_against_vanilla_mixture(self):
        # Given S_1, the second fixing has a vanilla payoff with strike 2K-S_1.
        # Integrate directly over the first increment and compare with an
        # independent normal quadrature over the orthogonal path residual.
        u, w = np.polynomial.legendre.leggauss(128)
        for t,k in [(1.,52.),(1.,65.),(4.,52.)]:
            dt = t/2
            split = (np.log(2*k/50)-(.05-.5*.3**2)*dt)/(.3*np.sqrt(dt))
            def integrate(func,lo,hi):
                z = (lo+hi)/2 + (hi-lo)*u/2
                return (hi-lo)/2*np.dot(w,func(z)*np.exp(-z**2/2))/np.sqrt(2*np.pi)
            def vanilla(z):
                first = 50*np.exp((.05-.5*.3**2)*dt+.3*np.sqrt(dt)*z)
                strike = 2*k-first
                price = bs_call(first,np.maximum(strike,1.e-12),dt,.05,.3)
                linear = first-strike*np.exp(-.05*dt)
                return .5*np.exp(-.05*dt)*np.where(strike>0,price,linear)
            reference = integrate(vanilla,-11.,split)+integrate(vanilla,split,11.)
            a = Asian(50.,k,t,.05,.3,2)
            def conditional(z):
                r = .3*np.sqrt(dt/5)*z[:,None]*np.array([-1.,1.])
                _,gap,c2,c3 = a.correction(r)
                return a.lo+gap-c2-c3
            actual = integrate(conditional,-11.,11.)
            self.assertAlmostEqual(reference,actual,places=10)

    def test_analytic_moments(self):
        # Direct expansion of E[(X_i-w_i)(X_j-w_j)(X_k-w_k)].
        a = Asian(**PAR,M=6)
        w = np.exp(a.mu+.5*np.diag(a.cov)+a.b*a.a)/a.M
        v,mix = centered_moments(w,a.cov)
        self.assertAlmostEqual(v,np.sum(np.outer(w,w)*np.exp(a.cov))-w.sum()**2,places=10)
        direct = np.zeros(a.M)
        e = np.exp(a.cov)
        for i,j,k in product(range(a.M),repeat=3):
            moment = e[i,j]*e[j,k]*e[k,i]-e[i,j]-e[j,k]-e[k,i]+2
            direct[i] += w[i]*w[j]*w[k]*moment
        np.testing.assert_allclose(mix,direct,atol=2e-11,rtol=0.)

    def test_gap_quadrature(self):
        nodes,weights = np.polynomial.legendre.leggauss(32)
        for t,k in [(1.,52.),(1.,65.),(4.,52.)]:
            a = Asian(50.,k,t,.05,.30,252)
            x = np.random.default_rng(779).standard_normal((64,a.M))
            z,r = a.decompose(x)
            np.testing.assert_allclose(r.mean(1),0.,atol=1.e-14)
            root,gap,_,_ = a.correction(r)
            for i,b in enumerate(root):
                stock = np.exp(a.mu+r[i]+a.b*b)
                self.assertAlmostEqual(stock.mean(),k,places=10)
                s = .5*(a.a+b)+.5*(a.a-b)*nodes
                diff = np.exp(a.mu+r[i]+s[:,None]*a.b).mean(1)-k
                val = a.discount*.5*(a.a-b)*np.sum(weights*diff*np.exp(-s**2/2))/np.sqrt(2*np.pi)
                self.assertAlmostEqual(val,gap[i],places=11)

    def test_parallel_conditional(self):
        a = Asian(**PAR,M=12)
        def run(p):
            return combine(a,[local_corrections(a,2033,71,i,p,3209) for i in range(p)])
        x = run(1)
        self.assertEqual(x["samples"],2033)
        for p in [2,5,7,37]:
            other = run(p)
            self.assertAlmostEqual(x["price"],other["price"],places=13)
            self.assertAlmostEqual(x["se"],other["se"],places=14)


if __name__ == "__main__":
    unittest.main()
