"""Price a discretely monitored arithmetic Asian call by conditioning on one normal."""
import math

import numpy as np


def normal_cdf(x):
    x = np.asarray(x)
    scaled = (-x/math.sqrt(2.)).ravel()
    return .5*np.fromiter(map(math.erfc,scaled), dtype=float, count=x.size).reshape(x.shape)


def threshold(weights, b, K, start):
    """Solve sum_i weights_i exp(b_i z) = K for each row of positive weights."""
    z = np.full(len(weights),start)
    for _ in range(40):
        values = weights*np.exp(b*z[:,None])
        mean = values.sum(1)
        # Newton on log(sum exp), whose derivative is a weighted mean of b.
        delta = np.log(mean/K)*mean/(values*b).sum(1)
        z -= delta
        if np.max(abs(delta)) < 1.e-12:
            return z
    raise ArithmeticError("exercise threshold did not converge")


def centered_moments(w, cov):
    """Second and mixed third moments of the sum of correlated lognormals."""
    f = np.expm1(cov)
    h = f @ w
    g = f*w
    triangle = ((g@f)*g).sum(1)
    mixed = w*(h**2 + 2*(f@(w*h)) + triangle)
    return float(w@h), mixed


class Asian:
    def __init__(self, S0, K, T, r, sigma, M):
        if min(S0,K,T,sigma) <= 0 or M < 1:
            raise ValueError("positive parameters and monitoring count required")
        self.K, self.M, self.step = K, M, sigma*math.sqrt(T/M)
        self.discount = math.exp(-r*T)
        times = np.arange(1,M+1)*(T/M)
        self.mu = np.log(S0)+(r-.5*sigma**2)*times
        sigma2 = sigma**2*np.minimum.outer(times,times)
        self.sd = math.sqrt(sigma2.mean())
        self.b = sigma2.mean(1)/self.sd
        self.cov = sigma2-np.outer(self.b,self.b)
        base = np.exp(self.mu+.5*np.diag(self.cov))/M
        self.a = threshold(base[None,:],self.b,K,0.)[0]
        self.lo = self.discount*(np.mean(S0*np.exp(r*times)*normal_cdf(self.b-self.a)) -
                                 K*normal_cdf(-self.a))
        weights = base*np.exp(self.b*self.a)
        d, q = weights@self.b, weights@(self.b**2)
        v2, third = centered_moments(weights,self.cov)
        phi = self.discount*math.exp(-.5*self.a**2)/math.sqrt(2*math.pi)
        self.d, self.v2 = d,v2
        self.av3, self.av2d = third.sum(), third@self.b
        self.c2 = phi/(2*d)
        self.c3 = phi*(q/d**3+self.a/d**2)/6
        self.c2d = -phi/(2*d**2)
        self.tail = normal_cdf(self.b-self.a)
        self.scalar_tail = normal_cdf(-self.a)

    def decompose(self, innovations):
        w = np.cumsum(innovations,axis=1)*self.step
        z = w.mean(1)/self.sd
        return z, w-z[:,None]*self.b

    def correction(self, residual):
        """Integrate the gap between the path and fixed-threshold stopping rules."""
        w = np.exp(self.mu+residual)/self.M
        t = threshold(w,self.b,self.K,self.a)
        tail = normal_cdf(self.b-t[:,None])-self.tail
        value = (w*np.exp(.5*self.b**2)*tail).sum(1)
        diff = self.discount*(value - self.K*(normal_cdf(-t)-self.scalar_tail))
        terms = w*np.exp(self.b*self.a)
        v = terms.sum(1)-self.K
        slope = (terms*self.b).sum(1)-self.d
        second = self.c2*(v*v-self.v2)
        third = self.c3*(v**3-self.av3)+self.c2d*(v*v*slope-self.av2d)
        return t,diff,second,third

    def draws(self, innovations):
        z, residual = self.decompose(innovations)
        stock = np.exp(self.mu+residual+z[:,None]*self.b)
        raw = self.discount*(stock.mean(1)-self.K)
        geo = self.discount*np.maximum(np.exp(self.mu.mean()+self.sd*z)-self.K,0.)
        payoff = np.maximum(raw,0.)
        gap = payoff - np.where(z>self.a,raw,0.)
        _,diff,second,third = self.correction(residual)
        return dict(plain=payoff, geometric=geo, threshold=self.lo+gap,
                    conditional=self.lo+diff, quadratic=self.lo+diff-second,
                    cubic=self.lo+diff-second-third)


def local_corrections(model, paths, chunk, rank, size, seed):
    """Three additive statistics for the small correction to the analytic bound."""
    from streams import work
    n, first, second = 0,0.,0.
    for block, count in work(paths,False,chunk,rank,size,"block"):
        rng = np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(block,)))
        _, residual = model.decompose(rng.standard_normal((count,model.M)))
        _, gap, c2, c3 = model.correction(residual)
        x = gap-c2-c3
        n += count
        first += float(x.sum())
        second += float(x@x)
    return n,first,second


def combine(model, results):
    n = sum(x[0] for x in results)
    first = math.fsum(x[1] for x in results)
    second = math.fsum(x[2] for x in results)
    if n < 2:
        raise ValueError("at least two draws required")
    price = model.lo+first/n
    se = math.sqrt(max(0.,second-first**2/n)/((n-1)*n))
    return dict(samples=n, price=float(price), se=se, lower=float(model.lo))


def main():
    import argparse
    import json
    from mpi4py import MPI
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=252)
    ap.add_argument("--paths", type=int, default=262144)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--T", type=float, default=1.)
    ap.add_argument("--K", type=float, default=52.)
    ap.add_argument("--seed", type=int, default=2024)
    a = ap.parse_args()
    comm = MPI.COMM_WORLD
    model = Asian(50.,a.K,a.T,.05,.30,a.steps)
    stats = local_corrections(model,a.paths,a.chunk,comm.rank,comm.size,a.seed)
    results = comm.gather(stats,root=0)
    if comm.rank == 0:
        out = combine(model,results)
        if out["samples"] != a.paths:
            raise RuntimeError("incomplete path count")
        print(json.dumps(dict(ranks=comm.size, **vars(a), **out)))


if __name__ == "__main__":
    main()
