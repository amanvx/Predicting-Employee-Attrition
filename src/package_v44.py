"""Export only the top new variant and quantify how far its ranks moved."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import kendalltau, rankdata
from sklearn.metrics import roc_auc_score
from build_v33 import digest
from compare_v38 import paired
from surveys_v44 import OUT


def main():
    sample = pd.read_csv('data/sample_submission.csv')
    test = pd.read_csv('data/test.csv',usecols=['id'])
    tr = pd.read_csv('data/train.csv',usecols=['attrition','id'])
    n = len(tr)
    assert len(sample)==299867 and sample.id.is_unique and test.id.equals(sample.id)
    assert sample.columns.tolist()==['id','attrition']
    np.testing.assert_array_equal(np.r_[tr.id,test.id],np.arange(n+len(test)))
    scores = pd.read_csv(OUT/'comparison.csv',index_col='model')
    best = scores.drop(index='v43').auc.idxmax()
    with np.load(OUT/'logits.npz') as a, np.load(OUT/'surveys.npz') as b:
        z,base,y,f = a[best],a['v43'],b['y'],b['f']
    np.testing.assert_array_equal(y,tr.attrition.eq('Yes').astype(int))
    np.testing.assert_array_equal(f,np.load('oof/folds_5skf.npy'))
    assert np.isfinite(z).all() and len(z)==n+len(test)
    assert abs(roc_auc_score(y,z[:n])-scores.loc[best,'auc'])<1e-12
    with np.load('oof/v43/v43.npz') as a:
        np.testing.assert_array_equal(a['ids'],test.id)
        np.testing.assert_allclose(expit(base[n:]),a['test'])
    p = expit(z[n:])
    stats = paired(y,base[:n],z[:n])
    stats['percent_pairs_changed'] = 50*(1-kendalltau(z[n:],base[n:]).statistic)
    stats['mean_rank_movement'] = abs(rankdata(z[n:])-rankdata(base[n:])).mean()
    assert stats['mean_rank_movement']>0
    # Simulate a 20% public split with training prevalence. AUC change
    # cannot exceed the sum of the P largest rank shifts / (P * N).
    rng = np.random.default_rng(44)
    bounds = []
    for _ in range(100):
        ids = n+rng.choice(len(test),round(.2*len(test)),replace=False)
        change = rankdata(z[ids])-rankdata(base[ids])
        pos = round(y.mean()*len(ids))
        bounds.append(np.partition(change,-pos)[-pos:].sum()/(pos*(len(ids)-pos)))
    stats['max_simulated_bound'] = max(bounds)
    dest = Path('submissions/v44/v44_digit_pairs.csv')
    dest.parent.mkdir(exist_ok=True,parents=True)
    sample.assign(attrition=p).to_csv(dest,index=False,float_format='%.17g')
    check = pd.read_csv(dest,float_precision='round_trip')
    assert check.columns.equals(sample.columns) and check.id.equals(sample.id)
    assert check.attrition.between(0.,1.,inclusive='neither').all()
    np.testing.assert_array_equal(check.attrition,p)
    np.savez(OUT/'v44.npz',oof=expit(z[:n]),test=p,ids=sample.id.values,folds=f)
    info = dict(file=dest.name,sha256=digest(dest),rows=len(check),model=best,
                auc=scores.loc[best,'auc'],wins=int(scores.loc[best,'wins_vs_v43']),**stats)
    pd.DataFrame([info]).to_csv(OUT/'manifest.csv',index=False)
    print(info)


if __name__=='__main__':
    main()
