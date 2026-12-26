"""Self-supervised reconstruction of masked employee attributes, followed by attrition fitting."""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from train_v38 import read_data
from train_v32_tokens import tokenize, fit_margin

OUT = Path("oof/v40")
DRIVERS = ("engagement_score", "burnout_score", "work_life_balance_score",
           "manager_support_score", "overtime_hours_per_week", "perceived_ai_job_risk",
           "performance_rating", "last_review_score", "years_since_promotion",
           "num_prior_companies", "training_hours", "salary_hike_pct")


def reconstruct(data, device):
    """Exclude every encoding of the masked field. No attrition labels are passed in."""
    rng = np.random.default_rng(402)
    split = rng.permutation(len(data)) % 2
    cols, names = [], []
    for name in data:
        pieces,_ = tokenize(data[[name]])
        cols.extend(pieces)
        names.extend([name]*len(pieces))
    x = np.column_stack(cols).astype('f')
    names = np.array(names)
    reconstruction, quality = [], []
    for j,name in enumerate(DRIVERS):
        target = np.floor(data[name].to_numpy(dtype=float))
        target = ((target-target.mean())/target.std()).astype('f')
        seen = np.ascontiguousarray(x[:, names!=name])
        mu = np.zeros(len(data),dtype='f')
        for k in range(2):
            tr = np.flatnonzero(split!=k)
            va = np.flatnonzero(split==k)
            params = dict(objective='reg:squarederror', device=device, tree_method='hist',
                          eta=.105,max_depth=4,min_child_weight=450,reg_lambda=100,
                          subsample=.9,colsample_bytree=.8,max_bin=128,nthread=6,seed=404+j*2+k)
            train = xgb.DMatrix(seen[tr],label=target[tr],nthread=6)
            val = xgb.DMatrix(seen[va],nthread=6)
            model = xgb.train(params,train,num_boost_round=150)
            mu[va] = model.predict(val)
            del train,val,model
        residual = target-mu
        reconstruction.extend([mu,residual,abs(residual),mu*residual])
        quality.append(dict(field=name,r2=float(1-np.mean(residual**2))))
        print(name, 'masked R2', round(quality[-1]['r2'],5), flush=True)
    features=np.column_stack(reconstruction)
    assert np.isfinite(features).all()
    pd.DataFrame(quality).to_csv(OUT/'reconstruction.csv',index=False)
    np.save(OUT/'reconstruction.npy',features)
    return features


def main(device, reuse):
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    data,y=read_data()
    aux=np.load(OUT/'reconstruction.npy') if reuse else reconstruct(data,device)
    fields,penalties=tokenize(data)
    x=np.column_stack(fields).astype('f')
    full=np.column_stack([x,aux])
    del data
    n=len(y)
    pred=np.zeros((len(x),4))
    folds=np.empty(n,dtype=np.int8)
    for k,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(x[:n],y)):
        folds[va]=k
        idx=np.r_[va,np.arange(n,len(x))]
        margin=fit_margin(fields,penalties,tr,y[tr])
        for j,design in enumerate((x,full)):
            train=xgb.DMatrix(design[tr],label=y[tr],base_margin=margin[tr],nthread=6)
            val=xgb.DMatrix(design[idx],base_margin=margin[idx],nthread=6)
            params=dict(objective='binary:logistic',device=device,tree_method='hist',eta=.06,
                        max_depth=3,min_child_weight=310,reg_lambda=110,reg_alpha=8,max_bin=256,
                        seed=4000+k,subsample=.93,colsample_bytree=.65,nthread=6)
            model=xgb.train(params,train,num_boost_round=520)
            for r,end in enumerate((210,520)):
                out=model.predict(val,output_margin=True,iteration_range=(0,end))
                pred[va,2*j+r]=out[:len(va)]
                pred[n:,2*j+r]+=out[len(va):]/5
            del train,val,model
        print('fold',k,'AUC',np.round([roc_auc_score(y[va],s) for s in pred[va].T],7),
              'seconds',round(time.monotonic()-start),flush=True)
    np.testing.assert_array_equal(folds,np.load('oof/folds_5skf.npy'))
    np.savez(OUT/'raw.npz',pred=pred,y=y,f=folds)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--reuse',action='store_true')
    main(**vars(parser.parse_args()))
