"""Fit paired ranking weights from sufficient statistics of score bins."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from build_v33 import report
from compare_v38 import paired
from model_v42 import sources

OUT=Path('oof/v43')


def moments(x,z,y,width,step=.025):
    # Round scores only for evaluating the current logistic loss, retaining
    # each original feature vector for the first and second derivatives.
    pos=y==1
    idx=np.rint(z/step).astype(int)
    idx-=idx.min()
    dim=idx.max()+1
    def sums(which):
        key=idx[which]
        values=x[which]
        sums=np.column_stack([np.bincount(key,weights=v,minlength=dim) for v in values.T])
        return np.bincount(key,minlength=dim),sums
    np1,xp=sums(pos)
    nn,xn=sums(~pos)
    grid=np.arange(dim)*step
    diff=grid[:,None]-grid[None,:]
    q=expit(-diff)
    g=q*np.exp(-.5*(diff/width)**2)
    h=g*(1-q)
    gradient=xp.T@(g@nn)-xn.T@(g.T@np1)
    diag=np.where(pos,(h@nn)[idx],(h.T@np1)[idx])
    cross=xp.T@h@xn
    curvature=x.T@(x*diag[:,None])-cross-cross.T
    return gradient,curvature,diag.sum()


def check_moments():
    rng=np.random.default_rng(43)
    x=rng.normal(size=(73,5))
    z=rng.integers(-40,50,73)*.025
    y=rng.integers(0,2,len(z))
    g,h,_=moments(x,z,y,1.)
    i,j=np.nonzero((y[:,None]==1)&(y[None,:]==0))
    diff=z[i]-z[j]
    a=x[i]-x[j]
    p=expit(-diff)
    w=np.exp(-.5*diff**2)
    np.testing.assert_allclose(g,a.T@(p*w),atol=1e-9)
    np.testing.assert_allclose(h,(a.T*(p*(1-p)*w))@a,atol=1e-9)


def run(trees):
    check_moments()
    OUT.mkdir(exist_ok=True,parents=True)
    y,f,z,ten,bank,pen=sources()
    n=len(y)
    # Intercepts cancel in pair differences. Keep slope fixed so that
    # near-pair comparisons cannot rescale the entire predictor arbitrarily.
    x,reg=bank[:,2:],pen[2:]
    with np.load('oof/v42/transfer.npz') as a:
        baseline=a['components_15000']
        source_term=baseline-a['reference']
    with np.load('oof/v42/v42.npz') as a:
        np.testing.assert_array_equal(a['folds'],f)
        np.testing.assert_allclose(expit(baseline[:n]),a['oof'])
        np.testing.assert_allclose(expit(baseline[n:]),a['test'])
    if trees:
        with np.load(OUT/'ranker.npz') as a:
            np.testing.assert_array_equal(a['folds'],f)
            np.testing.assert_array_equal(a['y'],y)
            pred=a['pred']
        labels=['control140','control340','rank140','rank340']
        standalone=dict(zip(labels,pred[:n].T))
        report(y,f,standalone).to_csv(OUT/'trees.csv')
        x=np.column_stack([x,pred[:,:2]-z[:,None],pred[:,2:]-pred[:,:2]])
        reg=np.r_[reg,300.,300.,300.,300.]
    x=x.astype(float)
    estimates={'v42':baseline}
    # Only within-fold pairs are compared, so that both scores in a pair
    # are from the same training split. Fit out of fold at the meta level.
    for name,width in [('global',np.inf),('medium',1.15),('near',.35),('tight',.12)]:
        grams=[]
        grads=[]
        for k in range(5):
            ids=np.flatnonzero(f==k)
            g,h,norm=moments(x[ids],z[ids],y[ids],width)
            p=expit(z[ids])
            factor=(p*(1-p)).sum()/norm
            grams.append(h*factor)
            grads.append(g*factor)
        grams,grads=np.array(grams),np.array(grads)
        for tag,shrink in [('standard',1.),('stable',3.)]:
            scores=z.copy()
            weights=[]
            for k in range(5):
                other=np.arange(5)!=k
                w=np.linalg.solve(grams[other].sum(0)+np.diag(reg*shrink),grads[other].sum(0))
                weights.append(w)
                val=np.flatnonzero(f==k)
                scores[val]+=x[val]@w
            scores[n:]+=x[n:]@np.mean(weights,axis=0)
            estimates[name+'_'+tag]=.8*scores+.2*ten+source_term
    estimates['average']=np.mean([v for key,v in estimates.items() if key!='v42'],axis=0)
    prefix='with_trees' if trees else 'pairs'
    np.savez(OUT/(prefix+'.npz'),**estimates)
    report(y,f,{k:v[:n] for k,v in estimates.items()}).to_csv(OUT/(prefix+'.csv'))
    pd.DataFrame({k:paired(y,baseline[:n],v[:n]) for k,v in estimates.items() if k!='v42'}).T.to_csv(
        OUT/(prefix+'_intervals.csv'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--trees',action='store_true')
    with threadpool_limits(limits=2):
        run(parser.parse_args().trees)
