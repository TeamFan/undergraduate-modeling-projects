"""Replenishment after observing closing inventory. Future shipments remain unknown."""
import numpy as np
import pandas as pd

from deliveries import ALPHA,PRICE,RES,WEEKS,LIMIT,data,fit
from planning import panels,failure_budget
from schedules import allocate,priority


def plans(m):
    reservations = pd.read_csv(RES/"reservations.csv",dtype={'question':str})
    stats = pd.read_csv(RES/"profiles.csv",dtype={'question':str})
    result = {}
    for row in stats[stats.selected.eq(True)].itertuples():
        x = np.zeros((len(m.ids),WEEKS),int)
        z = reservations[reservations.question==row.question]
        x[pd.Index(m.ids).get_indexer(z.id),z.week-1] = z.order
        ids = np.flatnonzero(x.sum(1)) if row.question=='2' else m.rank
        order = priority(m,ids,row.classes,row.tie)
        if not np.array_equal(allocate(m,order,x.sum(0)),x):
            raise ValueError("ledger does not match the priority list")
        result[row.question] = x,order,row.production,row.objective
    return result


def grid(m,order,demand):
    """Predict net receipts at the mean volumes of each law. Use the smaller value."""
    maximum = m.cap[order].sum()
    levels = np.arange(maximum,int(.55*demand),-100)[::-1]
    r = allocate(m,order,levels)
    groups = [[],[]]
    for material in range(3):
        ids = np.flatnonzero(m.mat==material)
        pooled = m.means[0,ids]@r[ids]
        local = sum(m.curves[i].mean(1)[r[i]] for i in ids)
        groups[0].append(pooled)
        groups[1].append(local)
    def expected(z):
        raw = np.cumsum(z,axis=0)
        used = np.clip(raw[:,:,None]-np.arange(8)*LIMIT,0,LIMIT)
        net = raw-used@m.rates[m.order]
        return -np.diff(np.r_[1/ALPHA,0.])@net
    forecast = np.minimum(*map(expected,groups))
    if np.any(np.diff(forecast)<-1.e-8):
        raise ValueError("nonmonotone receipts")
    return r,forecast


def choice(forecast,demand,buffer,stock):
    # stock is the observed surplus over two weeks of demand.
    need = demand*(1+buffer)-stock
    return np.minimum(np.searchsorted(forecast,need),len(forecast)-1)


def train(w,r,forecast,demand,values):
    """Compute every grid action's payoff, then run inventory policies forward."""
    raw = np.zeros((3,*w.shape))
    cache = np.empty((len(forecast),3,*w.shape))
    last = np.zeros(len(r),int)
    for j,x in enumerate(r.T):
        for i in np.flatnonzero(x!=last):
            a = np.array([last[i],x[i]])
            if w.law:
                z = w.m.curves[i][a[1]]-w.m.curves[i][a[0]]
                dx = z[w.draw(i)]
            else:
                dx = (a[1]-a[0])*w.draw(i)
            raw[w.m.mat[i]] += dx
        cache[j,0] = w.net(raw)
        cache[j,1] = np.einsum("i,its->ts",PRICE,raw)
        cache[j,2] = raw.sum(0)
        last = x
    stats = []
    for buffer in values:
        stock = np.zeros(w.n)
        ok = np.ones(w.n,bool)
        cost,volume = 0.,0.
        for t in range(WEEKS):
            j = choice(forecast,demand,buffer,stock)
            z = cache[j,:,t,np.arange(w.n)]
            stock += z[:,0]-demand
            ok &= stock>=-1.e-7
            cost += z[:,1].mean()
            volume += z[:,2].mean()
        stats.append((w.n-ok.sum(),cost,volume))
    return np.array(stats)


def simulate(w,r,forecast,demand,buffer):
    """Apply the action to each path without precomputing unused shipments."""
    raw = np.zeros((3,*w.shape))
    excess = np.zeros(w.n)
    # Cache just the random inputs needed by this policy.
    active = np.flatnonzero(r[:,-1])
    draws = {i:w.draw(i) for i in active}
    weights = -np.diff(np.r_[1/ALPHA,0.])
    for t in range(WEEKS):
        j = choice(forecast,demand,buffer,excess)
        for i in active:
            order = r[i,j]
            shipment = (w.m.curves[i][order,draws[i][t]] if w.law else order*draws[i][t])
            raw[w.m.mat[i],t] += shipment
        prefix = np.cumsum(raw[:,t],axis=0)
        net = prefix.copy()
        for k in range(len(w.loss)):
            net -= w.loss[k,t]*np.clip(prefix-k*LIMIT,0,LIMIT)
        excess += np.einsum("i,is->s",weights,net)-demand
    return raw


def main():
    model = fit(data(),8,True)
    worlds = panels(model)
    values = np.arange(51)/100
    rows = []
    for key,(_,order,demand,goal) in plans(model).items():
        if key=='cost':
            continue
        r,g = grid(model,order,demand)
        a,b,c = [train(w,r,g,demand,values) for w in worlds]
        worst = np.maximum.reduce([a,b,c])
        eligible = np.where(worst[:,0]<=failure_budget(key))[0]
        if not len(eligible):
            raise ValueError("no feasible buffer")
        best = eligible[worst[eligible,1 if goal=='cost' else 2].argmin()]
        for j,v in enumerate(values):
            rows.append(dict(question=key,buffer=v,misses_pooled=int(a[j,0]),
                             misses_size=int(b[j,0]),misses_calendar=int(c[j,0]),
                             cost=worst[j,1],volume=worst[j,2],
                             selected=j==best))
        print(key,values[best],a[best],b[best],c[best],flush=True)
    pd.DataFrame(rows).to_csv(RES/"feedback.csv",index=False)


if __name__=="__main__":
    main()
