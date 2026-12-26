"""Identities for the binned projector, its adjoint and masked TV selection."""
import unittest

import numpy as np

from footprint import Beam,accelerator,projections
from selection import fit,holdout,output,solve
from tomo import angles,grad,div


class Geometry(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(752)
        self.view = np.array([0.,17.6,45.,90.,133.,178.])
        self.det = 15

    def test_fine_grid(self):
        for r in (1,2):
            a = Beam(8,self.view,self.det,r)
            x = self.rng.random((8*r,8*r))
            fine = np.repeat(np.repeat(x,4//r,0),4//r,1)
            np.testing.assert_allclose(output(fine,8*r),x)
            np.testing.assert_allclose(a@x,projections(fine,self.view,self.det,4),atol=1e-13)
            np.testing.assert_allclose((a@x).reshape(-1,self.det).sum(1),x.sum()/r**2)

    def test_point_and_upper_bound(self):
        a = Beam(8,self.view,self.det,point=True)
        x = self.rng.random((8,8))
        np.testing.assert_allclose(a@x,projections(x,self.view,self.det,1),atol=1e-13)
        eye = np.eye(a.shape[1])
        dense = np.stack([a@v for v in eye],axis=1)
        self.assertLessEqual(np.linalg.norm(dense,2)**2,a.upper()+1.e-10)

    def test_products(self):
        with accelerator() as fn:
            for r,p in ((1,True),(1,False),(2,False)):
                a = Beam(8,self.view,self.det,r,point=p,kernel=fn)
                b = Beam(8,self.view,self.det,r,point=p)
                x = self.rng.normal(size=a.shape[1])
                y = self.rng.normal(size=a.shape[0])
                np.testing.assert_allclose(a@x,b@x,atol=1.e-13)
                np.testing.assert_allclose(a.adj(y),b.adj(y),atol=1.e-13)
                self.assertAlmostEqual(np.dot(a@x,y),np.dot(x,a.adj(y)),places=11)

    def test_difference_operator(self):
        x,p,q = self.rng.standard_normal((3,6,7))
        gx,gy = grad(x)
        self.assertAlmostEqual((p*gx+q*gy).sum(),-(div(p,q)*x).sum(),places=11)

    def test_holdout(self):
        a = Beam(8,self.view,self.det)
        m = holdout(a.m,a.d)
        b = self.rng.random(a.shape[0])
        first = solve(a,b,.01,a.upper(),m,30)
        b[~m] += 120.
        second = solve(a,b,.01,a.upper(),m,30)
        np.testing.assert_array_equal(first[0][0],second[0][0])
        self.assertEqual(first[2:],second[2:])
        self.assertLessEqual(first[3],first[2]+1e-9)
        self.assertTrue((first[0][1][~m]==0).all())

    def test_selection_and_refit(self):
        a = Beam(8,angles(7),self.det,r=2)
        b = a@self.rng.random(a.shape[1])
        x,path,s = fit(a,b,a.upper(),grid=[.03,.01],steps=40,block=80,limit=2)
        self.assertEqual(s['weight'],min(path,key=lambda p:p['mse'])['weight'])
        self.assertTrue(np.all((x>=0)&(x<=1)))
        for rec in path+[s]:
            self.assertGreaterEqual(rec['objective']+1e-10,rec['dual'])

    def test_small_detector(self):
        with self.assertRaises(ValueError):
            Beam(8,self.view,5)


if __name__=='__main__':
    unittest.main()
