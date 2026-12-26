"""Measure the effect of shrinkage on the v38 stack and compare AUC directly."""
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from train_v39 import OUT, data, paired, report


def stack():
    y,f,x,ten,base,five = data()
    n=len(y)
    z=.4*x[:,1]+.44*x[:,2]+.16*x[:,3]
    with np.load('oof/v38/raw.npz') as r:
        raw=r['logits']
        np.testing.assert_array_equal(r['folds'],f)
    a=np.column_stack([np.ones(len(z)),z,x-z[:,None],raw[:,1:4]-raw[:,:1],raw[:,4:]-z[:,None]])
    p=expit(z[:n])
    # The logistic Newton direction approximates the gradient at a strong prior.
    # The AUC direction uses the local class densities at each predicted score.
    hs,gs=[],[]
    for k in range(5):
        i=np.flatnonzero(f==k)
        b=a[i]
        obs=y[i]
        grad=obs-p[i]
        noise=p[i]*(1-p[i])
        bins=np.clip(np.floor((z[i]+10)*10).astype(int),0,150)
        hist=np.bincount(bins,minlength=151)
        from scipy.ndimage import gaussian_filter1d
        density=gaussian_filter1d(hist.astype(float),2.0)[bins]
        density/=density.mean()
        hs.append([(b.T*(noise*w))@b for w in (1.,density)])
        gs.append([b.T@(grad*w) for w in (1.,density)])
    hs,gs=np.asarray(hs),np.asarray(gs)
    preds={'v38':base}
    for label,g1,g2,g3,metric in [
        ('relaxed',10,40,60,0),('loose',2,10,20,0),('small',15,120,150,0),
        ('strong',150,600,800,0),('family',70,50,150,0),
        ('density',60,300,300,1),('density_loose',10,40,60,1)]:
        reg=np.diag(np.r_[0.,1.,np.full(9,g1),np.full(8,g2),np.full(5,g3)])
        oof=z.copy()
        weights=[]
        for k in range(5):
            sel=np.arange(5)!=k
            coef=np.linalg.solve(hs[sel,metric].sum(0)+reg,gs[sel,metric].sum(0))
            idx=np.flatnonzero(f==k)
            oof[idx]+=a[idx]@coef
            weights.append(coef)
        oof[n:]+=a[n:]@np.mean(weights,0)
        preds[label]=.8*oof+.2*ten
    report(y,f,{k:v[:n] for k,v in preds.items()}).to_csv(OUT/'shrinkage.csv')
    np.savez(OUT/'shrinkage.npz',**preds)
    pd.DataFrame({k:paired(y,base[:n],v[:n]) for k,v in preds.items()}).T.to_csv(OUT/'shrinkage_paired.csv')


if __name__=='__main__':
    with threadpool_limits(limits=4):
        stack()
