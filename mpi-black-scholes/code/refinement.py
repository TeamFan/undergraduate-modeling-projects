"""Joint mesh refinement with the strike and valuation spot on grid nodes."""
from pathlib import Path
import numpy as np
import pandas as pd

from bs import bs_call, bs_call_greeks, cn_grid

RES = Path(__file__).resolve().parent.parent / "results"


def panel():
    rows = []
    for ratio in (8,20):
        for half in (0,2,4):
            last = None
            for n in [200,400,800,1600,3200,6400,12800]:
                m = n//ratio
                s, v = cn_grid(52.,1.,.05,.3,200.,M=m,N=n,rannacher=half)
                h = s[1]
                x = s[1:-1]
                exact_delta, exact_gamma = bs_call_greeks(x,52.,1.,.05,.3)
                delta = (v[2:]-v[:-2])/(2*h)
                gamma = np.diff(v,n=2)/h**2
                win = (x>=.8*52.) & (x<=1.2*52.)
                at_k = np.argmin(abs(x-52.))
                rec = dict(N=n, M=m, ratio=ratio, half_steps=half,
                           price_error=abs(v[n//4]-bs_call(50.,52.,1.,.05,.3)),
                           delta_error=np.max(abs(delta[win]-exact_delta[win])),
                           gamma_error=np.max(abs(gamma[win]-exact_gamma[win])),
                           strike_gamma=gamma[at_k], exact_gamma=exact_gamma[at_k])
                for name in ("price","delta","gamma"):
                    key = name+"_error"
                    rec[name+"_order"] = np.log2(last[key]/rec[key]) if last else np.nan
                rows.append(rec)
                last = rec
    return pd.DataFrame(rows)


if __name__ == "__main__":
    panel().to_csv(RES/"cn_joint.csv",index=False)
