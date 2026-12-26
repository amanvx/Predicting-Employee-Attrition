"""Model residual structure in disagreements between out-of-fold predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from build_v33 import report
from compare_v38 import paired

OUT = Path('oof/v39')


def data():
    with np.load('oof/v38/specialists.npz') as a, np.load('oof/v38/models.npz') as b:
        y,f,x,ten = a['y'],a['f'],a['x'],a['enriched']
        baseline = b['joint']
    five = (baseline-.2*ten)/.8
    return y,f,x,ten,baseline,five


def design(x, z):
    # Fixed reference avoids injecting full-sample fitted weights as features.
    d = x-z[:,None]
    m = np.median(d,axis=0)
    s = np.maximum(.02,1.4826*np.median(abs(d-m),axis=0))
    w = np.clip((d-m)/s,-4,4)
    a = np.clip((z+2)/1.65,-3,3)
    scale = np.sqrt((w*w).mean(1)+.1)
    # Extreme disagreement can indicate saturation of one estimator.
    spread = np.column_stack([scale,np.abs(w),w*np.tanh(scale[:,None]-1),
                              w*(1-np.exp(-.5*w*w))])
    q = w[:,[0,1,2,3,5,6,7,8,9,11,12,16]]
    prod = np.column_stack([q[:,i]*q[:,j] for i in range(q.shape[1])
                             for j in range(i,q.shape[1])])
    return dict(spread=spread.astype('f'),pair=prod.astype('f'),
                risk=np.column_stack((w*a[:,None],np.abs(w)*a[:,None])).astype('f'))


def updates(y, f, base, design, penalties):
    # One penalized scoring step. Learn only from the other four folds.
    # Conditioning is unsupervised and does not use test outcomes.
    a = design
    a -= a.mean(0,dtype=float)
    a /= np.maximum(a.std(0,dtype=float),.05)
    h,g = [],[]
    for k in range(5):
        i = np.flatnonzero(f==k)
        p = expit(base[i])
        b = a[i].astype(float)
        g.append(b.T@(y[i]-p))
        b *= np.sqrt(p*(1-p))[:,None]
        h.append(b.T@b)
    h,g = np.array(h),np.array(g)
    scores = np.zeros((len(base),len(penalties)))
    for k in range(6):
        keep = np.arange(5)!=k
        ix = np.flatnonzero(f==k) if k<5 else slice(len(f),None)
        gram,gradient = h[keep].mean(0)*4,g[keep].mean(0)*4
        coefs = np.column_stack([np.linalg.solve(gram+lam*np.eye(len(gram)),gradient)
                                 for lam in penalties])
        scores[ix] = a[ix]@coefs
    return scores


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    y,f,x,ten,baseline,five = data()
    n=len(y)
    z=.4*x[:,1]+.44*x[:,2]+.16*x[:,3]
    preds={'v38':baseline}
    for kind,features in design(x,z).items():
        reg=[80000,500000,2500000]
        delta=updates(y,f,five,features,reg)
        for j,penalty in enumerate(reg):
            preds[f'{kind}_{penalty}']=baseline+.8*delta[:,j]
    # Unlearned controls for the split between partition families.
    for w in [.10,.15,.25]:
        preds[f'ten_{w}']=(1-w)*five+w*ten
    np.savez(OUT/'variants.npz',**preds)
    table=report(y,f,{k:v[:n] for k,v in preds.items()})
    table.to_csv(OUT/'scores.csv')
    pd.DataFrame({k:paired(y,baseline[:n],v[:n]) for k,v in preds.items()}).T.to_csv(OUT/'paired.csv')


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
