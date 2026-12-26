"""Capacity sensitivity to the duration and recurrence of supply runs."""
from dataclasses import replace
import numpy as np
import pandas as pd

from contracts import quantity
from deliveries import ALPHA,WEEKS,RES,data,fit
from planning import panels,optimise,ledgers


def recurring(delivered,width,count):
    """Largest weekly quantity in at least count disjoint runs of a given width."""
    n,t = delivered.shape
    if min(width,count)<1 or width>t:
        raise ValueError("invalid capacity window")
    windows = np.lib.stride_tricks.sliding_window_view(delivered,width,axis=1).min(-1)
    previous = np.full((n,t+1),np.inf)
    for _ in range(count):
        value = np.minimum(previous[:,:t-width+1],windows)
        previous = np.pad(np.maximum.accumulate(value,axis=1),((0,0),(width,0)))
    return previous[:,-1].astype(int)


def main():
    inputs = data()
    m = fit(inputs,8,True)
    worlds = panels(m)
    o,s = inputs[2:4]
    stats = dict(id=m.ids,orders=(o>0).sum(1),maximum=o.max(1),
                 comparable=((o>=.5*m.cap[:,None])&(o<=1.5*m.cap[:,None])&(o>0)).sum(1),
                 mean_pooled=m.cap*m.means[0],mean_size=m.cap*m.means[1])
    rows = []
    for width,runs in [(4,1),(4,2),(4,3),(4,4),(6,1),(8,1)]:
        cap = recurring(s,width,runs)
        if (cap>m.cap).any():
            raise ValueError("outside the estimated demand curves")
        stats[f"w{width}_runs{runs}"] = cap
        z = np.repeat(cap[:,None],WEEKS,axis=1)
        paths = [w.throughput(w.totals(z)) for w in worlds]
        limits = [quantity(v,int(.05*len(v))) for v in paths]
        ranking = np.argsort(-cap*m.means[0]/ALPHA[m.mat])
        rows.append(dict(width=width,runs=runs,positive=(cap>0).sum(),raw=cap.sum(),
                         overlap=len(set(ranking[:50])&set(m.rank[:50])),
                         pooled=limits[0],size=limits[1],calendar=limits[2],
                         demand=int(min(limits))))
    # The order-size curves on the full domain remain valid on the restricted grid.
    cap = stats['w4_runs2']
    ids = np.flatnonzero(cap)
    conservative = replace(m,cap=cap,rank=ids)
    full = np.repeat(cap[:,None],WEEKS,axis=1)
    ceiling = min(quantity(w.throughput(w.totals(full)),int(.03*w.n)) for w in worlds)
    d = int(ceiling)//1000*1000
    (x,_,_),search = optimise(conservative,worlds,ids,'repeat',d,'cost')
    weeks,flows = ledgers(conservative,x,'repeat',d)
    pd.DataFrame(search).to_csv(RES/"repeat_profiles.csv",index=False)
    pd.DataFrame(weeks).to_csv(RES/"repeat_inventory.csv",index=False)
    fields = "question week id material order T1 T2 T3 T4 T5 T6 T7 T8".split()
    pd.DataFrame(flows,columns=fields).to_csv(RES/"repeat_orders.csv",index=False)
    pd.DataFrame(stats).to_csv(RES/"support.csv",index=False)
    pd.DataFrame(rows).to_csv(RES/"persistence.csv",index=False)


if __name__=="__main__":
    main()
