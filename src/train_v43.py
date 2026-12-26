"""Pairwise boosting for S6E12. Each leaver competes with all stayers in the training split."""
import time
from pathlib import Path
import numpy as np
import lightgbm as lgb
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from train_v38 import read_data
from train_v32_tokens import tokenize,fit_margin

OUT=Path('oof/v43')


class PairLoss:
    """Compress opposing scores onto a fine grid to compute local RankNet gradients."""
    def __init__(self,y,sigma=1.15,step=.02):
        self.pos=np.asarray(y,dtype=bool)
        self.step=step
        self.end=round(14/step)
        delta=np.arange(-self.end,self.end+1)*step
        q=expit(-delta)
        w=np.exp(-.5*(delta/sigma)**2)
        self.g=q*w
        # Positive curvature approximation with the current kernel weights frozen.
        self.h=self.g*(1-q)

    def gradients(self,s):
        bucket=np.clip(np.rint(s/self.step).astype(np.int32)+self.end,0,2*self.end)
        # On the score grid, summing opponents is a pair of convolutions.
        n=len(self.g)
        plus=np.bincount(bucket,weights=self.pos,minlength=n)
        minus=np.bincount(bucket,minlength=n)-plus
        negative_grad=np.convolve(plus,self.g[::-1],mode='same')
        positive_grad=-np.convolve(minus,self.g,mode='same')
        grad=np.where(self.pos,positive_grad[bucket],negative_grad[bucket])
        hess=np.where(self.pos,np.convolve(minus,self.h,mode='same')[bucket],
                     np.convolve(plus,self.h,mode='same')[bucket])
        scale=.10/hess.mean()
        return grad*scale,np.maximum(hess*scale,1e-6)

    def __call__(self,preds,dataset):
        return self.gradients(preds)


def verify():
    # Check the orientation, curvatures and normalization against explicit pairs.
    r=np.random.default_rng(4300)
    s=r.integers(-250,251,256)*.02
    y=r.integers(0,2,len(s)).astype(bool)
    obj=PairLoss(y)
    gap=s[y,None]-s[~y][None,:]
    q=expit(-gap)
    w=np.exp(-.5*(gap/1.15)**2)
    a,b=w*q,w*q*(1-q)
    g,h=np.zeros_like(s),np.zeros_like(s)
    g[y],g[~y]=-a.sum(1),a.sum(0)
    h[y],h[~y]=b.sum(1),b.sum(0)
    scale=.1/h.mean()
    np.testing.assert_allclose(obj.gradients(s),[g*scale,h*scale],atol=1e-10)
    print('Explicit pair check passed',flush=True)


def main():
    verify()
    OUT.mkdir(exist_ok=True,parents=True)
    d,y=read_data()
    n=len(y)
    fields,penalties=tokenize(d)
    design=np.column_stack(fields).astype('f')
    del d
    f=np.load('oof/folds_5skf.npy')
    with np.load('oof/v42/labels.npz') as data:
        np.testing.assert_array_equal(data['y'],y)
        np.testing.assert_array_equal(data['folds'],f)
    pred=np.empty((len(design),4))
    pred[n:]=0
    start=time.monotonic()
    for k in range(5):
        tr,va=np.flatnonzero(f!=k),np.flatnonzero(f==k)
        ix=np.r_[va,np.arange(n,len(design))]
        margin=fit_margin(fields,penalties,tr,y[tr]).astype(float)
        ds=lgb.Dataset(design[tr],label=y[tr],init_score=margin[tr],free_raw_data=True)
        for j,objective in enumerate(('binary',PairLoss(y[tr]))):
            params=dict(objective=objective,metric='None',num_leaves=5,learning_rate=.066,
                        min_data_in_leaf=1300,lambda_l2=85,lambda_l1=5,feature_fraction=.71,
                        min_sum_hessian_in_leaf=150,max_bin=192,verbosity=-1,num_threads=6,
                        force_col_wise=True,seed=430+k)
            model=lgb.train(params,ds,num_boost_round=340)
            for r,end in enumerate((140,340)):
                score=margin[ix]+model.predict(design[ix],num_iteration=end,raw_score=True,num_threads=6)
                # Remove any intercept drift of the pairwise learner.
                score-=np.mean(score[len(va):]-margin[n:])
                pred[va,2*j+r]=score[:len(va)]
                pred[n:,2*j+r]+=score[len(va):]/5
            print('fold',k,'pair' if j else 'control',
                  [round(roc_auc_score(y[va],p),7) for p in pred[va,2*j:2*j+2].T],
                  'pairs',int(y[tr].sum()*(len(tr)-y[tr].sum())),
                  'seconds',round(time.monotonic()-start,1),flush=True)
        del ds
    assert np.isfinite(pred).all()
    np.savez(OUT/'ranker.npz',pred=pred,folds=f,y=y)


if __name__=='__main__':
    main()
