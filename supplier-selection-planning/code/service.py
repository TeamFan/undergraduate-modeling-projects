"""Fixed orders and replenishment on common, independent evaluation paths."""
import numpy as np
import pandas as pd

from contracts import Scenarios,at_capacity
from deliveries import PRICE,RES,WEEKS,data,fit
from feedback import plans,grid,simulate
from planning import panels


def wilson(ok):
    n = len(ok)
    v = 1.96**2/n
    p = np.mean(ok)
    mid = (p+.5*v)/(1+v)
    radius = np.sqrt(v*(p*(1-p)+.25*v))/(1+v)
    return p,mid-radius,mid+radius


def service_floor(rate,n,comparisons,alpha=.05):
    """Simultaneous one-sided binomial bound by Chernoff inversion and a union bound."""
    if not (0<=rate<=1 and n>0 and comparisons>=1 and 0<alpha<1):
        raise ValueError("invalid binomial comparison")
    limit = np.log(comparisons/alpha)/n
    if rate==0:
        return 0.
    if rate==1:
        return np.exp(-limit)
    lo,hi = 0.,rate
    for _ in range(60):
        p = (lo+hi)/2
        divergence = rate*np.log(rate/p)+(1-rate)*np.log((1-rate)/(1-p))
        if divergence>limit:
            lo = p
        else:
            hi = p
    return lo


def evaluate(w,raw,d):
    net = w.net(raw)
    supply = raw.sum(0)
    cost = np.einsum('i,its->s',PRICE,raw)
    inventory = 2*d+np.cumsum(net-d,axis=0)
    minimum = inventory.min(0)/d
    return pd.DataFrame(dict(ok=minimum>=2-1e-9,minimum=minimum,
                             nonnegative=minimum>=0,average=inventory.mean(0)/d,
                             final=inventory[-1]/d,cost=cost,
                             credited=cost-.72*(inventory[-1]-2*d),
                             volume=supply.sum(0),lost=(supply-w.received(supply)).sum(0),
                             A=raw[0].sum(0),B=raw[1].sum(0),C=raw[2].sum(0)))


def outcomes(model,schedules,n,seed,law,block,buffers):
    w = Scenarios(model,n,seed,law,block)
    records = {}
    for q,(x,order,d,_) in schedules.items():
        def collect(policy,raw,demand=d):
            records[q,policy] = evaluate(w,raw,demand)
        base = w.totals(x)
        collect("fixed",base)
        if q in ('cost','repeat'):
            continue
        r,pred = grid(model,order,d)
        collect("feedback",simulate(w,r,pred,d,buffers[q]))
        if q=='2':
            collect("full",w.totals(at_capacity(model,order)))
            lp = pd.read_csv(RES/"q2_order_plan.csv",index_col=0)
            raw = np.zeros_like(base)
            for i in pd.Index(model.ids).get_indexer(lp.index):
                qty = lp.loc[model.ids[i]].to_numpy()
                # The reference LP specifies real orders, so interpolate between
                # the two adjacent integer quantities at each fixed quantile.
                lo = np.floor(qty).astype(int)
                hi = np.ceil(qty).astype(int)
                fraction = (qty-lo)[:,None]
                raw[model.mat[i]] += (w.shipment(i,lo)*(1-fraction)+w.shipment(i,hi)*fraction)
            collect("safety_lp",raw)
        if q=='4':
            bound = pd.read_csv(RES/"net_capacity.csv")
            peak = int(bound.loc[bound.target==.95,'demand'].iloc[0])
            collect("ceiling",w.totals(at_capacity(model,order)),peak)
        # Exposure if the largest supplier misses the first delivery.
        i = model.rank[0]
        stress = base.copy()
        stress[model.mat[i],0] -= w.shipment(i,x[i])[0]
        collect("outage",stress)
    return pd.concat(records,names=['question','policy','path'])


def opening_stock(m,schedules):
    """Extra product units covering a missed first delivery at 97% in each panel."""
    target = {}
    for q,(x,_,d,_) in schedules.items():
        if q in ("cost","repeat"):
            continue
        s = 0.
        for w in panels(m):
            i = m.rank[0]
            raw = w.totals(x)
            raw[m.mat[i],0] -= w.shipment(i,x[i])[0]
            y = evaluate(w,raw,d)
            drawdown = (2-y.minimum.to_numpy())*d
            s = max(s,np.quantile(drawdown,.97,method="higher"))
        target[q] = np.ceil(s/100)*100
    return target


def main():
    model = fit(data(),8,True)
    schedules = plans(model)
    z = pd.read_csv(RES/"repeat_orders.csv")
    x = np.zeros((len(model.ids),WEEKS),int)
    x[pd.Index(model.ids).get_indexer(z.id),z.week-1] = z.order
    demand = int(pd.read_csv(RES/"repeat_inventory.csv").demand.iloc[0])
    schedules['repeat'] = x,None,demand,'cost'
    rows = pd.read_csv(RES/"feedback.csv",dtype={"question":str})
    buffers = rows[rows.selected].set_index('question').buffer.to_dict()
    reserve = opening_stock(model,schedules)
    results,contrasts = [],[]
    for panel,law,block in [('pooled',0,0),('size',1,0),('calendar',0,4)]:
        draws = [outcomes(model,schedules,2048,301700+j,law,block,buffers) for j in range(50)]
        data_set = pd.concat(draws,names=['batch'],keys=range(len(draws)))
        groups = data_set.groupby(['question','policy'])
        for (q,method),z in groups:
            prob,lo,hi = wilson(z.ok)
            vals = z.drop(columns='ok').mean().to_dict()
            extra = {}
            if method=='outage':
                d = schedules[q][2]
                extra = dict(extra_stock=reserve[q],protected=(z.minimum+reserve[q]/d>=2).mean())
            results.append(dict(panel=panel,question=q,policy=method,n=len(z),
                                service=prob,lower=lo,upper=hi,**vals,**extra,
                                rate=z.lost.sum()/z.volume.sum()))
        for a,b in [(('3','fixed'),('cost','fixed')),
                    (('2','fixed'),('2','safety_lp'))]+[
                        ((k,'feedback'),(k,'fixed')) for k in ('2','3','4')]:
            for metric in ('ok','cost','credited','volume','average','final','A','C'):
                diff = (groups.get_group(a)[metric].to_numpy(float)
                        -groups.get_group(b)[metric].to_numpy(float))
                contrasts.append(dict(panel=panel,left='_'.join(a),right='_'.join(b),
                                      metric=metric,difference=diff.mean(),
                                      se=diff.std(ddof=1)/np.sqrt(len(diff))))
        print(panel,groups.ok.mean().to_dict(),flush=True)
    # Count each policy-law pair and the buffered variants of the outages.
    count = len(results)+sum("protected" in row for row in results)
    for row in results:
        row["service_floor"] = service_floor(row["service"],row["n"],count)
        if "protected" in row:
            row["protected_floor"] = service_floor(row["protected"],row["n"],count)
    pd.DataFrame(results).to_csv(RES/"service.csv",index=False)
    pd.DataFrame(contrasts).to_csv(RES/"paired.csv",index=False)


if __name__=="__main__":
    main()
