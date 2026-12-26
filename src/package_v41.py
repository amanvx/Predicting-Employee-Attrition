"""Select one v41 experiment locally. No Kaggle upload or network calls."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import kendalltau,rankdata
from build_v33 import digest
from eval_v41 import OUT
from package_v38 import normal_rank

PREV=Path('submissions/v39/v39_public_residual.csv')
DEST=Path('submissions/v41')


def main():
    sample=pd.read_csv('data/sample_submission.csv')
    assert sample.columns.tolist()==['id','attrition']
    np.testing.assert_array_equal(sample.id,pd.read_csv('data/test.csv',usecols=['id']).id)
    np.testing.assert_array_equal(sample.id,np.arange(699689,999556))
    if digest(PREV)!='cfbf7882f7595bd73caf2a1d9b0a36d8bae513b66373be3cf43381ada0719052':
        raise ValueError('v39 file changed')
    prev=pd.read_csv(PREV,float_precision='round_trip')
    assert sample.id.equals(prev.id) and prev.id.is_unique
    frame=pd.read_csv(OUT/'assessment.csv',index_col=0)
    choice=frame.drop(index='control').dev.idxmax()
    row=frame.loc[choice]
    DEST.mkdir(parents=True,exist_ok=True)
    saved=[]
    def save(name,p,method):
        path=DEST/name
        assert len(p)==len(sample) and np.isfinite(p).all()
        sample.assign(attrition=p).to_csv(path,index=False,float_format='%.17g')
        check=pd.read_csv(path,float_precision='round_trip')
        assert check.columns.equals(sample.columns) and check.id.equals(sample.id)
        assert check.id.is_unique and check.attrition.between(0,1,inclusive='neither').all()
        np.testing.assert_array_equal(p,check.attrition)
        rank=rankdata(p)
        for old in [PREV,Path('submissions/v40/v40_public_weighted.csv')]:
            assert not np.array_equal(rank,rankdata(pd.read_csv(old,float_precision='round_trip').attrition))
        saved.append(dict(file=name,method=method,sha256=digest(path),rows=len(p),
                          pair_change_pct=50*(1-kendalltau(p,prev.attrition).statistic),
                          mean_rank_change=abs(rank-rankdata(prev.attrition)).mean()))

    # Separate clean outputs from the score-adjusted public file.
    for kind,source in [('transformer','transformer'),('ensemble','clean')]:
        candidates=[]
        for stage in ('dual','tuned'):
            metrics='transformer' if kind=='transformer' else 'scores'
            table=pd.read_csv(OUT/stage/(metrics+'.csv'),index_col=0)
            for key,score in table.auc.items():
                if key not in ('v38','v39_clean'):
                    candidates.append((score,stage,key))
        score,stage,key=max(candidates)
        with np.load(OUT/stage/(source+'.npz')) as a:
            save(f'v41_{kind}.csv',expit(a[key][699689:].astype(float)),stage+'_'+key)
        print(kind,stage,key,score)
    if row.dev>0 and row.audit>0 and row.min_proxy>0 and row.positive_folds>=4:
        with np.load(OUT/'adjustments.npz') as a:
            shift=a[choice]
        assert shift.shape==(len(sample),) and np.isfinite(shift).all()
        order=rankdata(normal_rank(prev.attrition)+shift,method='ordinal')
        save('v41_public_transformer.csv',np.sort(prev.attrition)[order-1],choice)
    results=pd.DataFrame(saved)
    results.to_csv(OUT/'manifest.csv',index=False)
    print(results.to_string(index=False))


if __name__=='__main__':
    main()
