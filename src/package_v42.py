"""Verify and export the highest pooled AUC model from the v42 comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score
from build_v33 import digest
from investigate_v42 import OUT, SOURCE


def main():
    candidates=[]
    for family in ('kernel','augmented','transfer'):
        table=pd.read_csv(OUT/(family+'.csv'),index_col='model')
        for name,row in table.iterrows():
            candidates.append((row.auc,family,name))
    score,family,name=max(candidates)
    with np.load(OUT/(family+'.npz')) as a:
        z,control=a[name],a['reference']
    with np.load(OUT/'labels.npz') as a:
        y,f,noise=a['y'],a['folds'],a['source_error']
    n=len(y)
    tr=pd.read_csv('data/train.csv')
    te=pd.read_csv('data/test.csv')
    sample=pd.read_csv('data/sample_submission.csv')
    assert sample.columns.tolist()==['id','attrition'] and len(sample)==299867
    np.testing.assert_array_equal(y,tr.attrition.eq('Yes').astype(int))
    np.testing.assert_array_equal(f,np.load('oof/folds_5skf.npy'))
    np.testing.assert_array_equal(te.id,sample.id)
    np.testing.assert_array_equal(np.r_[tr.id,te.id],np.arange(len(z)))
    assert np.isfinite(z).all() and abs(roc_auc_score(y,z[:n])-score)<1e-12
    if name=='components_15000':
        # Independent recomputation of the selected suffix tables directly
        # from the CSVs instead of reusing the intermediate matching codes.
        raw=pd.concat([pd.read_csv(SOURCE)[te.columns[1:]],tr[te.columns[1:]],te[te.columns[1:]]],
                      ignore_index=True)
        spec=pd.read_csv(OUT/'coefficients.csv').query('method==@name')
        adj=np.zeros(len(te))
        for key in ['suffix','income_end']:
            cols=raw.select_dtypes(include='float').columns if key=='suffix' else ['monthly_income']
            impact=np.zeros(len(z))
            for c in cols:
                values=np.rint(10*raw[c]).astype(int)%10 if key=='suffix' else raw[c]%100
                s=values.iloc[:len(noise)]
                est=pd.Series(noise).groupby(s).sum()/(s.value_counts()+30)
                impact+=values.iloc[len(noise):].map(est).fillna(0).to_numpy()
            impact=((impact-impact[:n].mean())/impact[:n].std()).clip(-5,5)
            adj+=impact[n:]*spec[key].mean()
        np.testing.assert_allclose(z[n:]-control[n:],adj,atol=1.e-7,rtol=1.e-6)
    dest=Path('submissions/v42')
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/'v42_source_transfer.csv'
    pred=expit(z[n:])
    sample.assign(attrition=pred).to_csv(path,index=False,float_format='%.17g')
    check=pd.read_csv(path,float_precision='round_trip')
    assert check.columns.equals(sample.columns) and check.id.equals(sample.id) and check.id.is_unique
    assert check.attrition.between(0,1,inclusive='neither').all()
    np.testing.assert_array_equal(check.attrition,pred)
    assert kendalltau(z[n:],control[n:]).statistic<1
    np.savez(OUT/'v42.npz',oof=expit(z[:n]),test=pred,folds=f,ids=sample.id.to_numpy())
    result=dict(file=path.name,sha256=digest(path),rows=len(check),family=family,model=name,
                auc=score,reference_auc=roc_auc_score(y,control[:n]))
    print(result)
    pd.DataFrame([result]).to_csv(OUT/'manifest.csv',index=False)


if __name__=='__main__':
    main()
