"""Integer reservations with cumulative inventory constraints under three supply laws."""
from itertools import product

import numpy as np
from contracts import at_capacity,quantity
from deliveries import ALPHA,LIMIT,PRICE,WEEKS


def priority(m,ids,classes,criterion):
    """Tie breaks within each material use full-lot statistics."""
    position = [classes.index(c) for c in "ABC"]
    def key(i):
        if criterion=='stable':
            tie = max(np.std(law[i]) for law in m.laws)
        elif criterion=='capacity':
            tie = -m.cap[i]
        else:
            raise ValueError(criterion)
        return position[m.mat[i]],tie,i
    return np.array(sorted(ids,key=key))


def allocate(m,order,volumes):
    """Integer prefix of a priority list. The last supplier may be partially used."""
    cap = m.cap[order]
    if volumes.min()<0 or volumes.max()>sum(cap):
        raise ValueError("order outside the available range")
    x = np.zeros((len(m.ids),len(volumes)),int)
    before = np.cumsum(cap)-cap
    x[order] = np.clip(volumes[None,:]-before[:,None],0,cap[:,None])
    return x


def table(m,order,w,volumes):
    """Net production and mean spending for each reservation level by week."""
    net = np.empty((len(volumes),*w.shape))
    cost = np.empty((len(volumes),WEEKS))
    mix = np.empty((len(volumes),WEEKS,3))
    previous = np.zeros((len(m.ids),WEEKS),int)
    raw = np.zeros((3,*w.shape))
    for j,v in enumerate(volumes):
        plan = allocate(m,order,v)
        for i in np.flatnonzero((previous!=plan).any(1)):
            raw[m.mat[i]] += w.shipment(i,plan[i])
            if previous[i].any():
                raw[m.mat[i]] -= w.shipment(i,previous[i])
        net[j] = w.net(raw)
        mix[j] = raw.mean(axis=2).T
        cost[j] = mix[j]@PRICE
        previous = plan
    return net,cost,mix


def reserve(m,order,worlds,demand,miss,objective,step=100):
    """Search a family of decreasing weekly quantities on a nested integer grid."""
    high = m.cap[order].sum()
    low = int(.55*demand)
    count = (high-low-WEEKS)//step
    periods = np.arange(WEEKS)
    volumes = high-periods[None,:]-step*np.arange(count+1)[:,None]
    net,cost,mix = zip(*(table(m,order,w,volumes) for w in worlds))
    idx = np.arange(WEEKS)
    need = demand*(idx+1)
    cache = {}

    def score(j):
        key = tuple(j)
        if key not in cache:
            stats = []
            for a,c,z in zip(net,cost,mix):
                success = (a[j,idx].cumsum(0)>=need[:,None]).all(0).sum()
                total = c[j,idx].sum()
                material = z[j,idx].sum(0)
                stats.append((a.shape[2]-success,total,*material))
            cache[key] = np.array(stats)
        return cache[key]

    best = None
    for power,h in product((.25,.5,.75,1.,1.5),range(0,2*count+1,4)):
        # j_t = clip(floor(b - h t^-power),0,J). Increasing b reduces every order.
        reserve_steps = np.ceil(h*(periods+1.)**(-power)).astype(int)
        def levels(b):
            return np.clip(b-reserve_steps,0,count)
        lo,hi = -1,count+h+1
        while lo+1<hi:
            mid = (lo+hi)//2
            if score(levels(mid))[:,0].max()<=miss:
                lo = mid
            else:
                hi = mid
        if lo<0:
            continue
        j = levels(lo)
        r = score(j)
        key = (r[:,1].max(),r[:,2:].sum(1).max())
        if objective=='volume':
            key = key[::-1]
        if best is None or key<best[0]:
            best = key,j,(power,h,lo),r
    if best is None:
        raise ValueError("no feasible weekly profile")
    key,j,(power,h,b),r = best
    j = j.copy()
    # Spend the remaining feasibility slack on whole grid increments.
    for t in idx[::-1]:
        stop = count if t==WEEKS-1 else j[t+1]
        lo,hi = j[t],stop+1
        while lo+1<hi:
            mid = (lo+hi)//2
            j[t] = mid
            if score(j)[:,0].max()<=miss:
                lo = mid
            else:
                hi = mid
        j[t] = lo
    r = score(j)
    x = allocate(m,order,volumes[j,idx])
    meta = dict(step=step,power=power,h=h,b=b,profiles=len(cache),
                cost=r[:,1].max(),volume=r[:,2:].sum(1).max(),
                misses_pooled=int(r[0,0]),misses_size=int(r[1,0]),
                misses_calendar=int(r[2,0]))
    return x,meta


def terminal_budget(m,w,ids,miss,demand):
    """Bound gross withdrawals from a full portfolio on the pooled paths."""
    if w.law or not 0<=miss<w.n:
        raise ValueError("the bound needs proportional deliveries and a nonempty success set")
    prefix = np.cumsum(w.totals(at_capacity(m,ids)),axis=0)
    weights = -np.diff(np.r_[1/ALPHA,0.])
    gross = np.einsum('i,its->ts',weights,prefix)
    loss = np.zeros_like(prefix)
    # h(q) - slope*q is piecewise linear. Check the truncated
    # carrier breakpoints and each material prefix at full orders.
    edges = []
    for k,rate in enumerate(w.loss):
        load = np.minimum(prefix,k*LIMIT)
        edges.append((load,loss))
        loss = loss+rate*np.clip(prefix-k*LIMIT,0,LIMIT)
    edges.append((prefix,loss))
    best,value = np.inf,None
    for slope in np.arange(1000,949,-1)/1000:
        excess = np.maximum.reduce([(1-slope)*load-lost for load,lost in edges])
        upper = (slope*gross+np.einsum('i,its->ts',weights,excess)).sum(0)
        available = np.partition(upper,miss)[miss:].mean()-WEEKS*demand
        if available/slope<best:
            best,value = available/slope,slope
    if best < -1.e-6:
        raise ValueError("terminal demand exceeds the full-order envelope")
    return max(best,0.),value


def lower_bound(m,w,ids,miss,demand,objective):
    """Fractional knapsack for savings from reducing full orders on pooled paths."""
    budget,slope = terminal_budget(m,w,ids,miss,demand)
    cost,output = [],[]
    for i in ids:
        rho = w.draw(i)
        low = np.partition(rho,w.n-miss-1,axis=1)[:,:w.n-miss].mean(1)
        price = PRICE[m.mat[i]] if objective=="cost" else 1.
        cost.extend(price*m.cap[i]*rho.mean(1))
        output.extend(m.cap[i]*low/ALPHA[m.mat[i]])
    cost,output = np.array(cost),np.array(output)
    # Withdrawing a lot with zero guaranteed output costs no budget.
    keep = output>0
    if not keep.any():
        return 0.,slope
    cost,output = cost[keep],output[keep]
    idx = np.argsort(cost/output)[::-1]
    remaining = budget-np.r_[0,output[idx].cumsum()[:-1]]
    return np.dot(cost[idx],1-np.clip(remaining/output[idx],0,1)),slope


def capacity_limits(m,worlds):
    all_orders = at_capacity(m,m.rank)
    distributions = [w.throughput(w.totals(all_orders)) for w in worlds]
    rows = []
    for p in (.90,.95,.96,.97,.98,.99):
        misses = int((1-p)*worlds[0].n+1e-9)
        a,b,c = (quantity(z,misses) for z in distributions)
        rows.append(dict(target=p,pooled=a,size=b,calendar=c,demand=int(min(a,b,c))))
    return rows
