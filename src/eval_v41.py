"""Out-of-fold Transformer evidence and controlled stack comparisons."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits
from build_v33 import report
from build_v37 import refit
from compare_v38 import paired
from train_v39 import data

OUT=Path('oof/v41')


def gather(y,f,stage):
    with np.load(OUT/'data.npz') as a:
        np.testing.assert_array_equal(a['y'],y)
        np.testing.assert_array_equal(a['f'],f)
        np.testing.assert_array_equal(a['ids'],pd.read_csv('data/test.csv',usecols=['id']).id)
        size=len(a['ids'])
        names=a['names']
    n=len(y)
    field=np.zeros((n+size,2,len(names)),dtype='f')
    for k in range(5):
        with np.load(OUT/f'{stage}_fold{k}.npz') as model:
            ix=model['va']
            np.testing.assert_array_equal(ix,np.flatnonzero(f==k))
            s=model['fields'].astype('f')
            assert s.shape==(len(ix)+size,2,len(names)) and np.isfinite(s).all()
            field[ix]=s[:len(ix)]
            field[n:]+=s[len(ix):]/5
    return field


def fit(stage):
    out=OUT/stage
    out.mkdir(exist_ok=True)
    y,f,x,ten,base,_=data()
    n=len(y)
    with np.load('oof/v39/shrinkage.npz') as a:
        prev=a['density']
    field=gather(y,f,stage)
    prior=logit(y.mean())
    totals=field.sum(axis=2)+prior
    both=totals.mean(axis=1)
    raw=field.reshape(len(field),-1)
    # Reweight the contribution of each conditional probability, with a
    # prior toward equal weights. Every row is scored by held-out weights.
    calibrated=refit(y,f,both,raw,np.full(raw.shape[1],120.))
    model=dict(csv_order=totals[:,0],driver_order=totals[:,1],both=both,calibrated=calibrated)
    np.savez(out/'transformer.npz',**model)
    report(y,f,{k:v[:n] for k,v in model.items()}).to_csv(out/'transformer.csv')
    print('Fitting the combined model',flush=True)
    z=.4*x[:,1]+.44*x[:,2]+.16*x[:,3]
    with np.load('oof/v38/raw.npz') as a:
        h=a['logits']
        np.testing.assert_array_equal(a['folds'],f)
    bank=np.column_stack([x-z[:,None],h[:,1:4]-h[:,:1],h[:,4:]-z[:,None]])
    reg=np.r_[np.full(9,60),np.full(13,300)]
    scores={'v38':base,'v39_clean':prev}
    for name,feat,penalty in [
            ('order_scores',totals-z[:,None],160.),
            ('mean_fields',field.mean(axis=1),1200.),
            ('separate_fields',raw,1500.),
            ('strong_shrinkage',raw,6000.)]:
        # Use original field features directly here so the Transformer
        # calibration fitted above does not become a second learned input.
        design=np.column_stack([bank,feat])
        five=refit(y,f,z,design,np.r_[reg,np.full(feat.shape[1],penalty)])
        scores[name]=prev+(.8*five+.2*ten-base)
        del design
    np.savez(out/'clean.npz',**scores)
    report(y,f,{k:v[:n] for k,v in scores.items()}).to_csv(out/'scores.csv')
    ci={k:paired(y,prev[:n],v[:n]) for k,v in scores.items() if k!='v39_clean'}
    pd.DataFrame(ci).T.to_csv(out/'paired.csv')
    print(pd.DataFrame(ci).T.to_string(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['dual','tuned'])
    with threadpool_limits(limits=4):
        fit(parser.parse_args().stage)
