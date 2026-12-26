"""Fit the ten-fold branch separately and compare it with the frozen reference."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from rank_v43 import OUT,moments
from fit_v38 import specialist_bank
from build_v37 import assemble
from build_v33 import report


def fit():
    ids=pd.read_csv('data/sample_submission.csv').id
    with np.load('oof/v38/specialists.npz') as a:
        y,f,old=a['y'],a['f'],a['enriched']
    n=len(y)
    _,x10,_,ten=assemble(y,f,ids)
    _,more=specialist_bank(y,f,ten)
    a=x10.to_numpy().astype(float)
    z=.5*a[:,:4].mean(1)+.5*a[:,4:9].mean(1)
    design=np.column_stack([a,more])-z[:,None]
    reg=np.r_[np.full(a.shape[1],120.),np.full(6,220.)]
    preds={'reference':old}
    for variant,width in [('global',np.inf),('medium',1.15),('near',.35)]:
        grads,grams=[],[]
        for k in range(10):
            i=np.flatnonzero(ten==k)
            g,h,m= moments(design[i],z[i],y[i],width)
            factor=.10*len(i)/m
            grads.append(g*factor)
            grams.append(h*factor)
        grams,grads=np.array(grams),np.array(grads)
        scores=z.copy()
        ws=[]
        for k in range(10):
            train=np.arange(10)!=k
            w=np.linalg.solve(grams[train].sum(0)+np.diag(reg),grads[train].sum(0))
            ws.append(w)
            i=np.flatnonzero(ten==k)
            scores[i]+=design[i]@w
        scores[n:]+=design[n:]@np.mean(ws,axis=0)
        preds[variant]=scores
    rank=np.mean([preds[k] for k in ('global','medium','near')],axis=0)
    with np.load(OUT/'pairs.npz') as a:
        reference=a['v42']
        both=a['average']
    table={'v42':reference,'pair5':both,'pair10':reference+.2*(rank-old),
           'both':both+.2*(rank-old)}
    np.savez(OUT/'joint.npz',**table)
    report(y,f,{k:s[:n] for k,s in table.items()}).to_csv(OUT/'joint.csv')
    report(y,f,{k:s[:n] for k,s in preds.items()}).to_csv(OUT/'ten.csv')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        fit()
