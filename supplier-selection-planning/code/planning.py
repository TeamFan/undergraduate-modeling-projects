"""Supplier portfolios and 24-week integer orders with carrier recourse."""
from itertools import product
import numpy as np
import pandas as pd

from deliveries import ALPHA,PRICE,D,LIMIT,WEEKS,RES,backtest,fit,data
from contracts import Scenarios,selection,transport
from schedules import priority,reserve,lower_bound,capacity_limits

N = 4096
SEED = 473


def panels(m):
    return [Scenarios(m,N,SEED,j) for j in (0,1)]+[Scenarios(m,N,SEED+1,0,4)]


def failure_budget(question):
    return int((.0425 if str(question)=='2' else .03)*N)


def optimise(m,worlds,ids,question,demand,objective):
    miss = failure_budget(question)
    rows = []
    best = None
    options = ('ABC',) if objective=='volume' else ('ACB','CAB','ABC','BAC','BCA','CBA')
    lb,slope = lower_bound(m,worlds[0],ids,miss,demand,objective)
    for classes,criterion in product(options,('stable','capacity')):
        order = priority(m,ids,classes,criterion)
        x,stats = reserve(m,order,worlds,demand,miss,objective)
        row = dict(question=question,objective=objective,production=demand,
                   classes=classes,tie=criterion,lower=lb,slope=slope,**stats)
        row['selected'] = False
        rows.append(row)
        key = (stats[objective],stats['volume'],stats['cost'])
        if best is None or key<best[0]:
            best = key,x,order,row
        print(question,classes,criterion,round(key[0],1),flush=True)
    best[-1]['selected'] = True
    return best[1:],rows


def ledgers(m,x,q,demand):
    f = transport(m,x)
    if (not np.array_equal(f.sum(2),x) or f.sum(0).max()>LIMIT or (f<0).any()
            or (x>m.cap[:,None]).any() or len(set(x.sum(0)))!=WEEKS):
        raise ValueError("invalid weekly plan")
    weekly = []
    stock = 2*demand
    for t in range(WEEKS):
        load = f[:,t].sum(0)
        loss = f[:,t]@m.rates
        production = ((x[:,t]-loss)/ALPHA[m.mat]).sum()
        stock += production-demand
        weekly.append(dict(question=q,week=t+1,demand=demand,raw=x[:,t].sum(),
                           purchase=PRICE[m.mat]@x[:,t],loss=loss.sum(),
                           net_product=production,stock=stock,
                           splits=np.count_nonzero((f[:,t]>0).sum(1)>1),
                           **{f"T{k+1}":y for k,y in enumerate(load)}))
    rows = [(q,t+1,m.ids[i],"ABC"[m.mat[i]],x[i,t],*f[i,t]) for i,t in zip(*np.nonzero(x))]
    return weekly,rows


def main():
    inputs = data()
    RES.mkdir(exist_ok=True)
    m = fit(inputs,*backtest(*inputs[1:4]))
    worlds = panels(m)
    selected,hist = selection(m,worlds,int(.05*N))
    pd.DataFrame(hist).to_csv(RES/"portfolios.csv",index=False)
    limits = capacity_limits(m,worlds)
    pd.DataFrame(limits).to_csv(RES/"net_capacity.csv",index=False)
    demand4 = next(z["demand"] for z in limits if z["target"]==.97)//1000*1000
    cases = [(2,selected,D,'cost'),(3,m.rank,D,'volume'),
             ('cost',m.rank,D,'cost'),(4,m.rank,demand4,'cost')]
    weekly,records,search = [],[],[]
    for q,ids,demand,objective in cases:
        (plan,order,stats),rows = optimise(m,worlds,ids,q,demand,objective)
        search.extend(rows)
        weeks,flows = ledgers(m,plan,q,demand)
        weekly.extend(weeks)
        records.extend(flows)
        print(q,stats,flush=True)
    pd.DataFrame(weekly).to_csv(RES/"inventory.csv",index=False)
    pd.DataFrame(records,columns="question week id material order T1 T2 T3 T4 T5 T6 T7 T8".split()
                 ).to_csv(RES/"reservations.csv",index=False)
    pd.DataFrame(search).to_csv(RES/"profiles.csv",index=False)


if __name__=="__main__":
    main()
