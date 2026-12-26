"""Fit a source-informed attrition classifier on the official five training folds."""
import argparse
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from train_v38 import read_data
from train_v32_tokens import tokenize,fit_margin
from investigate_v42 import OUT,SOURCE


def extras(d):
    src=pd.read_csv(SOURCE)
    a=d.monthly_income
    extras=[d.years_at_company-d.years_since_promotion,
            d.total_working_years-d.years_at_company,d.age-18-d.total_working_years,
            np.log(a/d.job_level.map(src.groupby('job_level').monthly_income.median()))]
    # Support and frequency of complete and recombined income tokens.
    for width in (1,2,3):
        b=src.monthly_income
        for query,ref in [(a//10**width,b//10**width),(a%10**width,b%10**width)]:
            extras.append(np.log1p(query.map(ref.value_counts()).fillna(0)))
    for key in ['monthly_income','overtime_hours_per_week','training_hours',
                'years_at_company','commute_minutes','total_working_years']:
        p=d[key].map(src[key].value_counts()).fillna(0).values
        q=d[key].map(d[key].value_counts()).values
        extras.extend([np.log1p(p),np.log((q+1)/(1+p))])
    return np.column_stack(extras).astype('f')


def main(device):
    start=time.monotonic()
    d,y=read_data()
    n=len(y)
    with np.load(OUT/'labels.npz') as a:
        np.testing.assert_array_equal(a['y'],y)
        f=a['folds']
    fields,penalties=tokenize(d)
    with np.load(OUT/'source.npz') as a:
        source=a['x']
    design=np.column_stack([*fields,source,extras(d)]).astype('f')
    del d,source
    preds=np.zeros((len(design),2))
    print('Input shape',design.shape,flush=True)
    for k in range(5):
        tr,va=np.flatnonzero(f!=k),np.flatnonzero(f==k)
        idx=np.r_[va,np.arange(n,len(design))]
        margin=fit_margin(fields,penalties,tr,y[tr])
        train=xgb.DMatrix(design[tr],label=y[tr],base_margin=margin[tr],nthread=6)
        val=xgb.DMatrix(design[idx],base_margin=margin[idx],nthread=6)
        params=dict(objective='binary:logistic',device=device,tree_method='hist',eta=.06,
                    max_depth=3,min_child_weight=310,reg_lambda=110,reg_alpha=8,max_bin=256,
                    seed=4000+k,subsample=.93,colsample_bytree=.65,nthread=6)
        model=xgb.train(params,train,num_boost_round=520)
        for j,end in enumerate([210,520]):
            out=model.predict(val,output_margin=True,iteration_range=(0,end))
            preds[va,j]=out[:len(va)]
            preds[n:,j]+=out[len(va):]/5
        del train,val,model
        print('fold',k,'AUC',[round(roc_auc_score(y[va],v),7) for v in preds[va].T],
              'time',round(time.monotonic()-start),flush=True)
    np.savez(OUT/'tree.npz',scores=preds,y=y,f=f)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    main(p.parse_args().device)
