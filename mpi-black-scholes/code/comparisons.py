"""Aggregate paired timing runs and independent prices, retaining their sampling units."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

from bs import estimates, merge
from streams import simulate_rank

RES = Path(__file__).resolve().parent.parent / "results"


def scaling(raw):
    out = []
    for mode, g in raw.groupby("mode"):
        wide = g.pivot(index="rep",columns="ranks",values="t_compute")
        wall = g.pivot(index="rep",columns="ranks",values="wall")
        count = len(wide)
        # Exhaust the empirical pairs bootstrap at five repetitions.
        if count <= 6:
            ix = np.array(list(product(range(count),repeat=count)))
        else:
            ix = np.random.default_rng(1248).integers(count,size=(20000,count))
        for p in wide.columns:
            record = dict(mode=mode,ranks=p)
            for tag,df in [("kernel",wide),("job",wall)]:
                base = df[1].to_numpy()
                t = df[p].to_numpy()
                boot = base[ix].mean(1)/t[ix].mean(1)
                lo,hi = np.quantile(boot,[.025,.975])
                record[tag] = base.mean()/t.mean()
                record[tag+"_lo"] = lo
                record[tag+"_hi"] = hi
                if p > 1:
                    diff = t-df[p-1].to_numpy()
                    record[tag+"_minus_prev"] = diff.mean()
                    record[tag+"_faster"] = int((diff < 0.).sum())
                    record[tag+"_diff_lo"],record[tag+"_diff_hi"] = np.quantile(
                        diff[ix].mean(1),[.025,.975])
            out.append(record)
    return pd.DataFrame(out)


def replications(df):
    rows = []
    rng = np.random.default_rng(6215)
    for opt,g in df[df.paths == df.paths.max()].groupby("option"):
        wide = g.pivot(index="rep",columns=["antithetic","estimator"],values="value")
        base = wide[False,"plain"].to_numpy()
        ia,ib = rng.integers(len(base),size=(2,10000,len(base)))
        for key in wide:
            x = wide[key].to_numpy()
            # Antithetic and ordinary paths have independent seeds. Fitted
            # controls share paths with the corresponding plain estimate.
            ratio = np.var(base[ia],axis=1)/np.var(x[ib if key[0] else ia],axis=1)
            lo,hi = np.quantile(ratio,[.025,.975])
            rows.append(dict(option=opt,antithetic=key[0],estimator=key[1],
                             replicate_vrf=np.var(base)/np.var(x),lo=lo,hi=hi))
    return pd.DataFrame(rows)


def blocks():
    rows = []
    prm = dict(S0=50.,K=52.,T=1.,r=.05,sigma=.30,M=252)
    for size in [1,2,3,4,6,8,10]:
        stats = [simulate_rank(200006,True,8191,q,size,2505,"block",**prm) for q in range(size)]
        result = estimates(merge(stats),**prm)
        if size==1:
            ref = result
        for k in ["euro","asian"]:
            rows.append(dict(ranks=size,option=k,samples=result["n"],min_pairs=min(x["n"] for x in stats),
                             max_pairs=max(x["n"] for x in stats),price=result[k]["cv"],
                             se=result[k]["cv_se"],diff=result[k]["cv"]-ref[k]["cv"],
                             diff_se=result[k]["cv_se"]-ref[k]["cv_se"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    scaling(pd.read_csv(RES/"scaling_raw.csv")).to_csv(RES/"scaling_intervals.csv",index=False)
    replications(pd.read_csv(RES/"mc_replications.csv")).to_csv(RES/"mc_between.csv",index=False)
    blocks().to_csv(RES/"block_streams.csv",index=False)
