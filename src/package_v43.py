"""Choose the leading out-of-fold ranker. Validate a single local Kaggle CSV."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import expit
from scipy.stats import kendalltau,rankdata
from sklearn.metrics import roc_auc_score
from compare_v38 import paired
from build_v33 import digest
from rank_v43 import OUT


def main():
    with np.load(OUT/'ranker.npz') as a:
        y,f=a['y'],a['folds']
    n=len(y)
    tr=pd.read_csv('data/train.csv',usecols=['id','attrition'])
    sample=pd.read_csv('data/sample_submission.csv')
    np.testing.assert_array_equal(y,tr.attrition.eq('Yes').astype(int))
    np.testing.assert_array_equal(f,np.load('oof/folds_5skf.npy'))
    np.testing.assert_array_equal(pd.read_csv('data/test.csv',usecols=['id']).id,sample.id)
    np.testing.assert_array_equal(np.r_[tr.id,sample.id],np.arange(999556))
    assert len(sample)==299867 and sample.id.is_unique and list(sample)==['id','attrition']
    options=[]
    for family in ('pairs','with_trees','joint'):
        frame=pd.read_csv(OUT/(family+'.csv'),index_col='model')
        baseline=frame.loc['v42']
        for name,row in frame.drop(index='v42').iterrows():
            gain=row-baseline
            options.append(dict(family=family,model=name,auc=row.auc,delta=gain.auc,
                                mean_fold_gain=gain.iloc[1:].mean(),fold_wins=int((gain.iloc[1:]>0).sum())))
    table=pd.DataFrame(options).sort_values('auc',ascending=False)
    table.to_csv(OUT/'comparison.csv',index=False)
    print(table.head(8).to_string(index=False))
    chosen=table.iloc[0]
    with np.load(OUT/(chosen.family+'.npz')) as a:
        z,base=a[chosen.model],a['v42']
    assert len(z)==len(sample)+n and np.isfinite(z).all()
    assert abs(roc_auc_score(y,z[:n])-chosen.auc)<1e-12
    stats=paired(y,base[:n],z[:n])
    with np.load('oof/v42/v42.npz') as a:
        np.testing.assert_allclose(expit(base[:n]),a['oof'])
        np.testing.assert_allclose(expit(base[n:]),a['test'])
    # Make the row-order comparison explicit. It never enters selection.
    rank=rankdata(z[n:])
    drift=abs(rank-rankdata(base[n:]))
    stats.update(mean_absolute_rank_change=drift.mean(),
                 percent_pairs_changed=50*(1-kendalltau(z[n:],base[n:]).statistic))
    assert drift.mean()>0
    np.savez(OUT/'v43.npz',oof=expit(z[:n]),test=expit(z[n:]),ids=sample.id.values,folds=f)
    dest=Path('submissions/v43/v43_pairwise.csv')
    dest.parent.mkdir(exist_ok=True,parents=True)
    sample.assign(attrition=expit(z[n:])).to_csv(dest,index=False,float_format='%.17g')
    check=pd.read_csv(dest,float_precision='round_trip')
    assert check.columns.equals(sample.columns) and check.id.equals(sample.id)
    np.testing.assert_array_equal(check.attrition,expit(z[n:]))
    assert check.attrition.between(0.,1.,inclusive='neither').all() and check.id.is_unique
    m=dict(file=dest.name,sha256=digest(dest),rows=len(check),**chosen.to_dict(),**stats)
    pd.DataFrame([m]).to_csv(OUT/'manifest.csv',index=False)
    print(m)


if __name__=='__main__':
    main()
