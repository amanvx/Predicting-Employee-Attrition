"""Evaluate incremental ranking signals on training proxies, then export locally."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata, kendalltau
from build_v33 import digest
from train_v39 import OUT, data, report, paired
from package_v38 import normal_rank

ANCHOR=Path('data/v39/p4_62/submission.csv')
PIN='cf419ac61e755913cfcb64d7b4427839a605e3e87813427216d901e0889718ee'
DEST=Path('submissions/v39')
TRANSFER=.25


def projection(signal, controls):
    a=np.column_stack([np.ones(len(signal)),*controls])
    return signal-a@np.linalg.lstsq(a,signal,rcond=None)[0]


def directions(x, model):
    p4,superbank,gpt,model=map(normal_rank,(x[:,1],x[:,2],x[:,3],model))
    # Avoid paying twice for GPT-2 and the tabular reference models.
    unique=projection(model,[superbank,gpt,p4])
    cutoff=np.quantile(abs(unique),.975)
    unique=np.clip(unique,-cutoff,cutoff)
    common=.5*(p4+superbank)
    proxies={'super':.8*superbank+.2*gpt, 'p4':.8*p4+.2*gpt, 'mix':.8*common+.2*gpt}
    return proxies,unique


def evaluate():
    y,f,x,_,_,_=data()
    n=len(y)
    with np.load(OUT/'shrinkage.npz') as z:
        model=z['density']
    proxies,d=directions(x[:n],model[:n])
    scores={}
    comparisons={}
    for k,ref in proxies.items():
        scores[k]=ref
        for w in (.25,.5,1.):
            key=f'{k}_{w}'
            scores[key]=ref+w*d
            comparisons[key]=paired(y,ref,scores[key])
    table=report(y,f,scores)
    table.to_csv(OUT/'proxy.csv')
    pd.DataFrame(comparisons).T.to_csv(OUT/'proxy_paired.csv')
    for k in proxies:
        if not (table.loc[f'{k}_{TRANSFER}']>table.loc[k]).all():
            raise ValueError('Inconsistent proxy gains')
    _,test_delta=directions(x[n:],model[n:])
    return test_delta


def export(delta):
    if digest(ANCHOR)!=PIN:
        raise ValueError('Unexpected public file version')
    sample=pd.read_csv('data/sample_submission.csv')
    assert len(sample)==299867 and sample.id.is_unique
    np.testing.assert_array_equal(sample.id,pd.read_csv('data/test.csv',usecols=['id']).id)
    np.testing.assert_array_equal(sample.id,np.arange(699689,999556))
    def read(path):
        df=pd.read_csv(path,float_precision='round_trip')
        assert df.columns.equals(sample.columns) and df.id.equals(sample.id)
        assert df.attrition.between(0,1,inclusive='neither').all()
        return df.attrition.to_numpy()
    public=read(ANCHOR)
    # Conservative transfer because the public base has no matching OOF.
    adjusted=normal_rank(public)+TRANSFER*delta
    pred=np.sort(public)[rankdata(adjusted,method='ordinal')-1]
    DEST.mkdir(exist_ok=True,parents=True)
    out=DEST/'v39_public_residual.csv'
    sample.assign(attrition=pred).to_csv(out,index=False,float_format='%.17g')
    np.testing.assert_array_equal(read(out),pred)
    records=[]
    for path in [ANCHOR,Path('submissions/submission_v35_public.csv'),
                 *Path('submissions/v38').glob('v38_public*.csv')]:
        old=read(path)
        shift=abs(rankdata(pred)-rankdata(old))
        assert shift.mean()>0
        records.append(dict(reference=str(path),mean_rank_shift=shift.mean(),
                            pct_pairs_reversed=50*(1-kendalltau(pred,old).statistic)))
    print(pd.DataFrame(records).to_string(index=False))
    pd.DataFrame(records).to_csv(OUT/'rank_comparison.csv',index=False)
    pd.DataFrame([dict(file=out.name,sha256=digest(out),rows=len(pred))]).to_csv(OUT/'manifest.csv',index=False)


if __name__=='__main__':
    export(evaluate())
