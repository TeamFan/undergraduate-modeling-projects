"""Independent replications and timing comparisons for the Asian controls."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bs import geometric_asian_call
from conditional import Asian

RES = Path(__file__).resolve().parent.parent / "results"
CASES = [(1,52),(4,52),(1,65)]
BATCH, CHUNK, REPS = 16384, 2048, 80


def params(t,k):
    return dict(S0=50., K=k, T=t, r=.05, sigma=.30, M=252)


def baseline(prm, rng, n):
    """Arithmetic and geometric calls, using only path sums."""
    m, t = prm["M"], prm["T"]
    grid = np.arange(1,m+1)*t/m
    mu = np.log(prm["S0"])+(prm["r"]-.5*prm["sigma"]**2)*grid
    disc = np.exp(-prm["r"]*t)
    w = rng.standard_normal((n,m)).cumsum(1)
    log_s = mu + prm["sigma"]*np.sqrt(t/m)*w
    return np.array([disc*np.maximum(a-prm["K"],0.)
                     for a in (np.exp(log_s).mean(1),np.exp(log_s.mean(1)))])


def pilot(prm):
    rng = np.random.default_rng([7101,prm["T"],prm["K"]])
    x,y = np.hstack([baseline(prm,rng,CHUNK) for _ in range(BATCH//CHUNK)])
    return np.cov(x,y)[0,1]/y.var(ddof=1)


def batch(prm, beta, rep):
    rng = np.random.default_rng([7102,prm["T"],prm["K"],rep])
    model = Asian(**prm)
    blocks = [model.draws(rng.standard_normal((CHUNK,prm["M"]))) for _ in range(BATCH//CHUNK)]
    data = {name:np.concatenate([bb[name] for bb in blocks]) for name in blocks[0]}
    data["geometric"] = data["plain"]-beta*(data["geometric"]-geometric_asian_call(**prm))
    for method, x in data.items():
        yield dict(T=prm["T"],K=prm["K"],batch=rep,n=len(x),pilot_beta=beta,
                   lower=model.lo,method=method,price=x.mean(),se=x.std(ddof=1)/np.sqrt(len(x)))


def timing(prm, beta, rep, method):
    rng = np.random.default_rng([7103,prm["T"],prm["K"],rep+1])
    start = perf_counter()
    if method == "geometric":
        target = geometric_asian_call(**prm)
        def draw():
            x,y = baseline(prm,rng,CHUNK)
            return x-beta*(y-target)
    else:
        model = Asian(**prm)
        def draw():
            _, w = model.decompose(rng.standard_normal((CHUNK,model.M)))
            _, gap, c2, c3 = model.correction(w)
            return model.lo+gap-c2-c3
    x = np.concatenate([draw() for _ in range(BATCH//CHUNK)])
    price = x.mean()
    return dict(T=prm["T"],K=prm["K"],rep=rep,method=method,price=price,seconds=perf_counter()-start)


def summary(t,k,df,clock):
    pick = df[(df["T"]==t)&(df.K==k)]
    x = pick.pivot(index="batch",columns="method",values="price")
    g = x.geometric
    costs = clock[(clock["T"]==t)&(clock.K==k)].groupby("method").seconds.median()
    rng = np.random.default_rng([7104,t,k])
    ix = rng.integers(len(g),size=(10000,len(g)))
    base = np.var(g.to_numpy()[ix],axis=1)
    for name, v in x.items():
        ratio = g.var()/v.var()
        lo,hi = np.quantile(base/np.var(v.to_numpy()[ix],axis=1), [.025,.975])
        se2 = (pick.loc[pick.method==name,"se"]**2).mean()
        cost = costs.get(name,np.nan)
        yield dict(T=t,K=k,method=name,n=BATCH,batches=len(v),price=v.mean(),
                   batch_sd=v.std(),mean_se=v.std()/np.sqrt(len(v)),rms_se=np.sqrt(se2),
                   vrf=ratio,vrf_lo=lo,vrf_hi=hi,median_seconds=cost,
                   time_adjusted=ratio*costs.geometric/cost,
                   contrast=(v-x.cubic).mean(),contrast_se=(v-x.cubic).std()/np.sqrt(len(v)))


def main():
    rows,clock = [],[]
    for t,k in CASES:
        prm = params(t,k)
        beta = pilot(prm)
        for rep in range(REPS):
            rows.extend(batch(prm,beta,rep))
        for rep in range(-1,10):
            for method in (["geometric","cubic"] if rep%2==0 else ["cubic","geometric"]):
                r = timing(prm,beta,rep,method)
                if rep >= 0:
                    clock.append(r)
        print(t,k,"complete",flush=True)
    df = pd.DataFrame(rows)
    times = pd.DataFrame(clock)
    df.to_csv(RES/"asian_batches.csv",index=False)
    times.to_csv(RES/"asian_cost.csv",index=False)
    pd.DataFrame([row for t,k in CASES for row in summary(t,k,df,times)]).to_csv(
        RES/"asian_controls.csv",index=False)


if __name__ == "__main__":
    main()
