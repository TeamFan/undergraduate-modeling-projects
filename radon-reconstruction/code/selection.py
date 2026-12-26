"""Select a TV weight from measured detector bins and refit on the full scan."""
import csv
from time import perf_counter
import numpy as np

import common
from tomo import angles, grad, div, tv
from footprint import Beam, accelerator, projections


def holdout(m,d,split=0):
    """Same count per angle and a fixed split independent of the observation."""
    rng = np.random.default_rng([20, m, split])
    keep = np.ones((m,d),bool)
    for row in keep:
        row[rng.choice(d,size=max(1,d//8),replace=False)] = False
    return keep.ravel()


def solve(A,b,weight,upper,keep=None,iters=600,init=None,sigma=.12,alpha=.5):
    """Primal-dual iterations on [0,1] with a data mask and isotropic TV."""
    n = A.n
    scale = np.sqrt(A.m)
    radius = weight*np.sqrt(A.mass)/alpha
    tau = .99/(sigma*(upper/A.m+8*alpha**2))
    if keep is None:
        keep = np.ones_like(b,dtype=bool)
    if init is None:
        x = np.zeros((n,n))
        y = np.zeros_like(b,dtype=float)
        u = np.zeros_like(x)
        v = np.zeros_like(x)
    else:
        x,y,u,v = init
    bar = x
    for _ in range(iters):
        y = np.where(keep,(y+(sigma/scale)*(A@bar-b))/(1+sigma),0.)
        gx,gy = grad(bar)
        u = u+sigma*alpha*gx
        v = v+sigma*alpha*gy
        z = np.maximum(1.,np.sqrt(u*u+v*v)/radius)
        u /= z
        v /= z
        h = A.adj(y).reshape(n,n)/scale-alpha*div(u,v)
        old = x
        x = np.clip(old-tau*h,0.,1.)
        bar = 2*x-old
    residual = A@x-b
    primal = .5/A.m*np.sum(residual[keep]**2)+weight*np.sqrt(A.mass)*tv(x)
    dual = -.5*np.sum(y*y)-(b[keep]@y[keep])/scale+np.minimum(h,0.).sum()
    return (x,y,u,v),residual,primal,dual


def output(x,n):
    r = len(x)//n
    return x.reshape(n,r,n,r).mean((1,3))


def fit(A, b, upper, split=0, grid=common.TV_LAMBDAS, steps=400, block=600, limit=5):
    """Return a refitted image, the holdout path, and the primal and dual values."""
    if steps<1 or block<1 or limit<1 or len(grid)==0 or min(grid)<=0:
        raise ValueError("positive iteration budgets and TV weights required")
    keep = holdout(A.m,A.d,split)
    path = []
    best = np.inf
    state = None
    for weight in sorted(grid,reverse=True):
        sigma = max(.006,.2*np.sqrt(weight))
        state,z,p,q = solve(A,b,weight,upper,keep,steps,state,sigma)
        loss = np.mean(z[~keep]**2)
        path.append(dict(weight=weight,mse=loss,objective=p,dual=q))
        if loss<best:
            best = loss
            chosen = weight
            start = state
    sigma = max(.006,.2*np.sqrt(chosen))
    for i in range(limit):
        start,z,p,q = solve(A,b,chosen,upper,iters=block,init=start,sigma=sigma)
        if p-q<=.01*p:
            break
    return start[0],path,dict(weight=chosen,mse=best,steps=(i+1)*block,objective=p,dual=q)


def experiment(kernel,m,r,point,phantoms,split=0):
    detector = int(np.ceil(np.sqrt(2)*common.N))+1
    theta = angles(m)
    A = Beam(common.N,theta,detector,r,common.F,point,kernel)
    upper = A.upper()
    for name,hi in phantoms.items():
        b0 = projections(hi,theta,detector,common.F)
        target = common.coarse(hi)
        model_error = np.linalg.norm(A@output(hi,A.n)-b0)/np.linalg.norm(b0)
        for eta in common.CRIME_NOISE:
            for seed in (common.SEEDS if split==0 else [0]):
                k = dict(phantom=name,angles=m,noise=eta,seed=seed,split=split,
                         grid=A.n,point=point)
                b,_ = common.add_noise(b0,eta,m,seed)
                x,path,s = fit(A,b,upper,split)
                recon = output(x,common.N)
                error = np.linalg.norm(recon-target)/np.linalg.norm(target)
                stats = dict(**k,**s,model_error=model_error,rel_err=error)
                yield stats,[dict(**k,**row) for row in path],recon


def write(name,rows):
    with (common.RES/name).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator=chr(10))
        writer.writeheader()
        writer.writerows(rows)


def main():
    phantoms = common.phantoms_fine()
    scores,path,examples = [],[],{}
    common.RES.mkdir(exist_ok=True)
    with accelerator() as kernel:
        for m in (10,45,180):
            for r,point,split in [(2,False,0),(1,True,0),(1,False,0),(2,False,1)]:
                t0 = perf_counter()
                for s,p,x in experiment(kernel,m,r,point,phantoms,split):
                    scores.append(s)
                    path.extend(p)
                    if r==2 and split==0 and s['noise']==.01 and s['seed']==0:
                        examples[f"{s['phantom']}_{m}"] = x
                    print(m,r,point,split,s['phantom'],s['noise'],s['seed'],s['rel_err'],
                          f"{perf_counter()-t0:.2f}s",flush=True)
    write("selection.csv",scores)
    write("selection_path.csv",path)
    np.savez_compressed(common.RES/"selected_examples.npz",**examples)


if __name__=="__main__":
    main()
