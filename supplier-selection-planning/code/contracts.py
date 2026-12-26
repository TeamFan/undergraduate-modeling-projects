"""Scenario screening, net receipts and allocation to eight carriers."""
from functools import lru_cache

import numpy as np
from deliveries import ALPHA,D,LIMIT,WEEKS,LEVELS


class Scenarios:
    """Paired draws by supplier and carrier, invariant to the plan evaluated."""
    def __init__(self,market,n,seed,law,block=0):
        self.m,self.n,self.seed,self.law = market,n,seed,law
        self.shape = (WEEKS,n)
        self.calendar = None
        if block:
            if WEEKS%block or law!=0:
                raise ValueError("calendar stress requires pooled ratios and whole blocks")
            rng = np.random.default_rng([seed,500])
            starts = rng.integers(0,market.history.shape[1]-block+1,(WEEKS//block,1,n))
            self.calendar = (starts+np.arange(block)[None,:,None]).reshape(self.shape)
        rates = []
        for k in market.order:
            rng = np.random.default_rng([seed,600+int(k)])
            l = market.losses[k]
            values = rng.choice(l[l>0],self.shape)
            if block:
                historical = l[self.calendar]
                values = np.where(historical>0,historical,values)
            rates.append(values)
        self.loss = np.stack(rates)
        self.prefix = np.concatenate([np.zeros((1,*self.shape)),
                                      LIMIT*np.cumsum(self.loss,axis=0)])
        self.draw = lru_cache(32)(self._draw)

    def _draw(self,i):
        rng = np.random.default_rng([self.seed,int(i),self.law])
        if self.law:
            return rng.integers(0,LEVELS,self.shape,dtype=np.uint8)
        v = rng.choice(self.m.laws[0][i],self.shape)
        if self.calendar is not None:
            a = self.m.history[i,self.calendar]
            v = np.where(np.isnan(a),v,a)
        return v

    def shipment(self,i,x):
        if self.law:
            return self.m.curves[i][np.asarray(x)[:,None],self.draw(i)]
        return x[:,None]*self.draw(i)

    def totals(self,plan):
        raw = np.zeros((3,*self.shape))
        for i in np.flatnonzero(plan.max(1)):
            raw[self.m.mat[i]] += self.shipment(i,plan[i])
        return raw

    def received(self,q):
        """Receipts for a raw prefix q in the expected-loss carrier order."""
        if q.max()>len(self.loss)*LIMIT+1.e-5:
            raise ValueError("too much to transport")
        j = np.minimum((q/LIMIT).astype(int),len(self.loss)-1)[None,:,:]
        lost = np.take_along_axis(self.prefix,j,0)[0]
        marginal = np.take_along_axis(self.loss,j,0)[0]
        return q-lost-(q-LIMIT*j[0])*marginal

    def net(self,raw):
        prefix = raw.cumsum(0)
        weights = -np.diff(np.r_[1/ALPHA,0.])
        return sum(w*self.received(q) for w,q in zip(weights,prefix))

    def throughput(self,raw):
        """Largest constant production preserving two weeks at every prefix."""
        return (self.net(raw).cumsum(0)/np.arange(1,WEEKS+1)[:,None]).min(0)


def quantity(paths,miss):
    return np.partition(paths,miss)[miss]


def at_capacity(m,ids):
    x = np.zeros((len(m.ids),WEEKS),int)
    x[list(ids)] = m.cap[list(ids),None]
    return x


def candidates(volume,k,miss):
    """Enumerate every k-set passing the first-week gross supply test."""
    n,s = volume.shape
    suffix = np.zeros((n+1,k+1,s))
    for i in range(n-1,-1,-1):
        suffix[i,1:] = np.maximum(suffix[i+1,1:],volume[i]+suffix[i+1,:-1])

    def search(i,left,total,selected):
        if n-i<left or np.count_nonzero(total+suffix[i,left]<D-1e-7)>miss:
            return
        if not left:
            yield selected
            return
        yield from search(i+1,left-1,total+volume[i],selected+(i,))
        yield from search(i+1,left,total,selected)

    yield from search(0,k,0.,())


def selection(m,worlds,miss):
    """Minimum cardinality on the three scenario panels, then highest joint margin."""
    order = m.rank
    first = [np.array([w.shipment(i,np.full(WEEKS,m.cap[i]))[0]/ALPHA[m.mat[i]]
                       for i in order]) for w in worlds]
    history = []
    for k in range(1,len(order)+1):
        count = paired = ok = 0
        best = None
        for rows in candidates(first[0],k,miss):
            count += 1
            if any(quantity(f[list(rows)].sum(0),miss)<D-1.e-7 for f in first[1:]):
                continue
            paired += 1
            ids = order[list(rows)]
            x = at_capacity(m,ids)
            margin = []
            for w in worlds:
                p = w.throughput(w.totals(x))
                margin.append(quantity(p,miss))
                if margin[-1]<D:
                    break
            if min(margin)<D:
                continue
            ok += 1
            if best is None or min(margin)>best[0]:
                best = min(margin),ids
        history.append(dict(k=k,gross_first=count,all_first=paired,feasible=ok))
        if best is not None:
            return best[1],history
    raise ValueError("insufficient deliveries")


def whole_fit(todo,space):
    """Find an exact fill, if one exists, among the unallocated lots of one material."""
    if sum(todo.values())<=space:
        return list(todo)
    mask = (1<<(space+1))-1
    prior = {}
    reachable = 1
    for i,size in todo.items():
        prior[i] = reachable
        reachable |= (reachable<<int(size))&mask
        if reachable>>space:
            break
    if not reachable>>space:
        return []
    subset = []
    for i,bits in reversed(prior.items()):
        if not ((bits>>space)&1):
            subset.append(i)
            space -= int(todo[i])
    return subset


def transport(m,plan):
    """Minimum mean loss. Break ties by allocating efficient materials first."""
    result = np.zeros((len(plan),WEEKS,len(m.order)),int)
    for t in range(WEEKS):
        j,space = 0,LIMIT
        for b in range(3):
            todo = {i:plan[i,t] for i in np.flatnonzero((m.mat==b)&(plan[:,t]>0))}
            while todo:
                if not space:
                    j,space = j+1,LIMIT
                fits = whole_fit(todo,space)
                if not fits:
                    fits = sorted(todo,key=todo.get,reverse=True)
                for i in fits:
                    q = min(space,int(todo[i]))
                    result[i,t,m.order[j]] += q
                    todo[i] -= q
                    space -= q
                    if not todo[i]:
                        del todo[i]
                    if not space:
                        break
    return result
