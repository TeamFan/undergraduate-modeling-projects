"""Project piecewise-constant pixels through a binned detector, with a matched adjoint."""
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


@contextmanager
def accelerator():
    """Build a temporary C++17 kernel for repeated forward and adjoint products."""
    with TemporaryDirectory() as folder:
        target = Path(folder)/"beam.so"
        subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-O3","-shared","-fPIC",
                        str(Path(__file__).with_name("beam.cpp")),"-o",str(target)],check=True)
        fn = ctypes.CDLL(str(target)).apply
        vec = np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
        idx = np.ctypeslib.ndpointer(np.uint16,flags="C_CONTIGUOUS")
        fn.argtypes = [ctypes.c_int]*4+[ctypes.c_double,idx,vec,vec,vec,vec]
        fn.restype = None
        yield fn


def points(n):
    y,x = np.indices((n,n))
    return (x-(n-1)/2).ravel(), ((n-1)/2-y).ravel()


def projections(image, angles, bins, factor):
    """The fine-grid hat projector followed by detector binning and area scaling."""
    x,y = points(len(image))
    b = []
    for theta in np.radians(angles):
        width = bins*factor
        s = x*np.cos(theta)+y*np.sin(theta)+(width-1)/2
        k = np.floor(s).astype(int)
        if k.min() < 0 or k.max()+1 >= width:
            raise ValueError("detector does not cover the image")
        f = s-k
        u = image.ravel()
        z = np.bincount(k,(1-f)*u,minlength=width)+np.bincount(k+1,f*u,minlength=width)
        b.append(z.reshape(bins,factor).sum(1)/factor**2)
    return np.asarray(b).ravel()


class Beam:
    """Coarse detector with a point or subpixel model at resolution r*n."""
    def __init__(self, n, angles, bins=143, r=1, factor=4, point=False, kernel=None):
        if n<2 or r not in (1,2) or factor<1 or factor%r or len(angles)==0 or not 3<=bins<65536 or (point and r!=1):
            raise ValueError("incompatible pixel or detector grid")
        self.n, self.m, self.d = r*n, len(angles), bins
        self.shape = (self.m*bins,self.n**2)
        self.mass = 1./r**2
        self.kernel = kernel
        self.k = np.empty((self.m,self.n**2),np.uint16)
        self.low = np.zeros(self.k.shape)
        self.high = np.zeros(self.k.shape)
        x,y = points(self.n)
        dx,dy = points(factor//r)
        for a,theta in enumerate(np.radians(angles)):
            c,s = np.cos(theta),np.sin(theta)
            pos = (x*c+y*s)/r+(bins-1)/2
            k = np.floor(pos+.5).astype(int)
            if k.min() < 1 or k.max()+1 >= bins:
                raise ValueError("detector needs a one-bin margin")
            self.k[a] = k
            if point:
                self.low[a] = np.maximum(k-pos,0.)
                self.high[a] = np.maximum(pos-k,0.)
            else:
                v = factor*(pos-k)+(factor-1)/2
                for z in dx*c+dy*s:
                    self.low[a] += np.clip(-v-z,0.,1.)/factor**2
                    self.high[a] += np.clip(v+z-factor+1,0.,1.)/factor**2

    def product(self,x,transpose):
        x = np.ascontiguousarray(x,dtype=float).reshape(-1)
        if x.size!=self.shape[int(not transpose)]:
            raise ValueError("wrong input size")
        out = np.zeros(self.shape[int(transpose)])
        if self.kernel is not None:
            self.kernel(int(transpose),self.m,self.n**2,self.d,self.mass,
                        self.k,self.low,self.high,x,out)
            return out
        for a,(k,l,h) in enumerate(zip(self.k,self.low,self.high)):
            w = self.mass-l-h
            row = slice(a*self.d,(a+1)*self.d)
            if transpose:
                z = x[row]
                out += l*z[k-1]+w*z[k]+h*z[k+1]
            else:
                for offset,t in [(k-1,l),(k,w),(k+1,h)]:
                    out[row] += np.bincount(offset,t*x,minlength=self.d)
        return out

    def __matmul__(self,x):
        return self.product(x,False)

    def adj(self,y):
        return self.product(y,True)

    def upper(self, steps=10):
        """For positive v and B=A^T A, its spectral radius is <= max_i (Bv)_i/v_i."""
        v = np.ones(self.shape[1])
        for _ in range(steps):
            w = self.adj(self@v)
            upper = np.max(w/v)
            v = w/np.max(w)
        return float(upper)
