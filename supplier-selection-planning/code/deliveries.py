"""Historical order-size effects and simulation inputs for 24-week contracts."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT/"results"
ALPHA = np.array([.60,.66,.72])
PRICE = np.array([1.20,1.10,1.00])
D = 28200
WEEKS = 24
LIMIT = 6000


def data():
    o,s = pd.read_excel(ROOT/"data/attachment1_suppliers.xlsx",sheet_name=None).values()
    t = pd.read_excel(ROOT/"data/attachment2_transporters.xlsx")
    if (not o.iloc[:,:2].equals(s.iloc[:,:2]) or not o.columns[2:].equals(s.columns[2:])
            or not t.columns[1:].equals(o.columns[2:])):
        raise ValueError("Supplier IDs, materials and weeks must line up")
    return (o.iloc[:,0].to_numpy(),o.iloc[:,1].map("ABC".index).to_numpy(),
            o.iloc[:,2:].to_numpy(float),s.iloc[:,2:].to_numpy(float),
            t.iloc[:,1:].to_numpy(float)/100.)


def capacity(s,w=4):
    return np.lib.stride_tricks.sliding_window_view(s,w,axis=1).min(-1).max(1).astype(int)


def distribution(x,y,q,k=0,additive=False):
    """Empirical raw deliveries for order q. x and y include positive orders only."""
    if k:
        d = np.abs(np.log(x/q))
        keep = d<=np.partition(d,min(k,len(d))-1)[min(k,len(d))-1]
        x,y = x[keep],y[keep]
    v = y*q/x
    if additive:
        v = np.minimum(1.,y/x)*q+np.maximum(y-x,0.)
    return np.minimum(1.5*q,v)


def crps(v,y):
    """Mean CRPS for an empirical distribution v evaluated at observations y."""
    z = np.sort(v)
    b = ((2*np.arange(len(z))+1-len(z))@z)/len(z)**2
    return np.abs(z[:,None]-y).mean(0)-b


def backtest(mat,o,s):
    """Three sequential 48-week prediction blocks with a fixed origin in each."""
    rec = []
    methods = [(0,False),(0,True)]+[(n,a) for n in (4,8,16,32) for a in (False,True)]
    for end in (96,144,192):
        cap = capacity(s[:,:end])
        for i in range(len(o)):
            ix = o[i,:end]>0
            if not ix.any():
                continue
            x,y = o[i,:end][ix],s[i,:end][ix]
            a = ALPHA[mat[i]]
            future = o[i,end:end+48]
            for q in np.unique(future[future>0]):
                t = end+np.where(future==q)[0]
                actual = s[i,t]/a
                near = .5*cap[i]<=q<=cap[i]
                for n,add in methods:
                    for contract in ((False,True) if near else (False,)):
                        z = cap[i] if contract else q
                        v = distribution(x,y,z,n,add)*(q/z)/a
                        e = v.mean()-actual
                        rec.extend(zip(t+1,[near]*len(t),[contract]*len(t),[n]*len(t),
                                       [add]*len(t),crps(v,actual),abs(e),e))
    results = pd.DataFrame(rec,columns="week near contract k additive crps mae bias".split())
    results['period'] = np.where(results.week<=192,'validation','test')
    fields = ['period','near','contract','k','additive']
    summary = results.groupby(fields).agg(n=('crps','size'),crps=('crps','mean'),
                                         mae=('mae','mean'),bias=('bias','mean')).reset_index()
    valid = summary.query("period=='validation' and near and not contract")
    chosen = valid.loc[valid.crps.idxmin()]
    extra = []
    for end in (96,144,192):
        cap = capacity(s[:,:end])
        for i,c in enumerate(cap):
            ix = o[i,:end]>0
            curve = response(o[i,:end][ix],s[i,:end][ix],c,int(chosen.k),bool(chosen.additive))
            for t in range(end,end+48):
                q = o[i,t]
                if not 0<q<=c:
                    continue
                z = curve[int(q)]/ALPHA[mat[i]]
                y = s[i,t]/ALPHA[mat[i]]
                extra.append((t+1,q>=.5*c,'monotone',chosen.k,chosen.additive,crps(z,y).item(),
                              abs(z.mean()-y),z.mean()-y,'test' if t>=192 else 'validation'))
    results['contract'] = results.contract.map({False:'size',True:'fixed'})
    results = pd.concat([results,pd.DataFrame(extra,columns=results.columns)],ignore_index=True)
    # Compare laws on the same support, including the curves defined only up to capacity.
    results = results.loc[results.near]
    results.groupby(fields).agg(n=('crps','size'),crps=('crps','mean'),mae=('mae','mean'),
                                bias=('bias','mean')).to_csv(RES/"forecast.csv")
    # Paired blocks preserve all supplier observations within each week.
    test = results.loc[results.period.eq("test")].copy()
    test = test[(test.k.eq(0) & ~test.additive & test.contract.eq("size"))
                | (test.k.eq(chosen.k) & test.additive.eq(chosen.additive))]
    test['version'] = np.where(test.k==0,'pooled',test.contract)
    paired = test.groupby(['version','week']).agg(n=('crps','size'),loss=('crps','sum'))
    paired.to_csv(RES/"forecast_weeks.csv")
    rng = np.random.default_rng(884)
    weeks = (rng.integers(0,48,(10000,12,1))+np.arange(4))%48
    base = paired.loc["pooled"]
    for v in ("size","fixed","monotone"):
        d = (base.loss-paired.loc[v].loss).to_numpy()
        avg = d[weeks].sum((1,2))/base.n.to_numpy()[weeks].sum((1,2))
        print(v, np.quantile(avg,[.025,.975]))
    return int(chosen.k),bool(chosen.additive)


@dataclass
class Market:
    ids: np.ndarray
    mat: np.ndarray
    cap: np.ndarray
    laws: tuple
    losses: np.ndarray
    rates: np.ndarray
    order: np.ndarray
    means: np.ndarray
    rank: np.ndarray
    history: np.ndarray
    curves: list


def fit(inputs,k,add):
    ids,mat,o,s,losses = inputs
    cap = capacity(s)
    pools,local = [],[]
    cal = np.full_like(o,np.nan)
    curves = []
    for i,c in enumerate(cap):
        ix = o[i]>0
        x,y = o[i,ix],s[i,ix]
        cal[i,ix] = np.minimum(y/x,1.5)
        pools.append(cal[i,ix] if len(x) else np.zeros(1))
        curves.append(response(x,y,c,k,add))
        local.append(curves[-1][-1]/c if c else np.zeros(1))
    laws = (pools,local)
    rates = np.array([l[l>0].mean() for l in losses])
    means = np.array([[p.mean() for p in law] for law in laws])
    rank = np.argsort(-(cap*means[0]/ALPHA[mat]))
    rank = rank[cap[rank]>0]
    if 1.5*cap.sum()>LIMIT*len(rates):
        raise ValueError("some deliveries could exceed the fleet capacity")
    return Market(ids,mat,cap,laws,losses,rates,np.argsort(rates),means,rank,cal,curves)


LEVELS = 64


def isotonic(y):
    """Euclidean projection on the cone of nondecreasing sequences."""
    mean = []
    size = []
    for val in y:
        n = 1
        while mean and mean[-1]>val:
            m = size.pop()
            val = (n*val+m*mean.pop())/(n+m)
            n += m
        size.append(n)
        mean.append(val)
    return np.repeat(mean,size)


def response(x,y,c,k,additive):
    """Order-indexed monotone quantiles, one row for each integer order 0,...,c."""
    if c==0:
        return np.zeros((1,LEVELS))
    q = np.arange(1,c+1)[:,None]
    d = np.abs(np.log(x/q))
    r = min(k,len(x))-1
    keep = d<=np.partition(d,r,axis=1)[:,r:r+1]
    raw = q*(y/x)
    if additive:
        raw = q*np.minimum(1.,y/x)+np.maximum(y-x,0.)
    v = np.sort(np.where(keep,np.minimum(raw,1.5*q),np.inf),axis=1)
    level = (np.arange(LEVELS)+.5)/LEVELS
    raw = v[np.arange(c)[:,None],(level*keep.sum(1)[:,None]).astype(int)]
    result = np.zeros((c+1,LEVELS))
    for j in range(LEVELS):
        result[1:,j] = isotonic(raw[:,j])
    return result


if __name__=="__main__":
    inputs = data()
    RES.mkdir(exist_ok=True)
    print("selected",backtest(*inputs[1:4]))
