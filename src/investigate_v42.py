"""Audit original versus competition records and encode values for source matching."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder

OUT=Path('oof/v42')
SOURCE=Path('data/orig/employee_attrition_hr_2026.csv')


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    tr=pd.read_csv('data/train.csv')
    te=pd.read_csv('data/test.csv')
    src=pd.read_csv(SOURCE)
    np.testing.assert_array_equal(np.r_[tr.pop('id'),te.pop('id')],np.arange(999556))
    ys=src.pop('attrition').map({'Yes':1,'No':0}).values
    y=tr.pop('attrition').map({'Yes':1,'No':0}).values
    src=src[tr.columns]
    assert len(src)==5000 and list(tr)==list(te)
    n=len(tr)
    complete=pd.concat([src,tr,te],ignore_index=True)
    assert not complete.isna().any().any()
    rows=[]
    for k,v in [('original',src),('competition_train',tr),('competition_test',te)]:
        rows.append(dict(dataset=k,rows=len(v),income_in_source=v.monthly_income.isin(src.monthly_income).mean(),
                    tenure_gt_career=(v.years_at_company>v.total_working_years).mean(),
                    promotion_gt_tenure=(v.years_since_promotion>v.years_at_company).mean(),
                    career_gt_age_minus_18=(v.total_working_years>v.age-18).mean(),
                    complete_matches=len(v.merge(src.drop_duplicates(),on=list(v),how='inner'))))
    summary=pd.DataFrame(rows)
    print(summary.to_string(index=False),flush=True)
    summary.to_csv(OUT/'dataset_checks.csv',index=False)
    detail=[]
    # Quantify how much the target rate changes at integer boundaries
    # compared with interior steps for the same survey scale.
    for c in tr.select_dtypes(include='float').columns:
        counts=tr.assign(y=y).groupby(c).y.agg(['mean','size'])
        delta=counts['mean'].diff().abs()
        ok=(counts['size']>=200)&(counts['size'].shift()>=200)&np.isclose(counts.index.to_series().diff(),.1)
        whole=np.isclose(counts.index%1,0)
        detail.append(dict(field=c,boundary_steps=(ok&whole).sum(),interior_steps=(ok&~whole).sum(),
                       boundary_delta=delta[ok&whole].mean(),interior_delta=delta[ok&~whole].mean()))
    d=pd.DataFrame(detail)
    print(d.to_string(index=False),flush=True)
    d.to_csv(OUT/'steps.csv',index=False)
    # The source residual separates labels unexplained by smooth HR trends.
    s=src.copy()
    num=s.select_dtypes(include='number').columns
    cat=s.columns.difference(num)
    x=np.column_stack([((s[num]-s[num].mean())/s[num].std()).values,
                       OneHotEncoder(sparse_output=False).fit_transform(s[cat])])
    prob=cross_val_predict(LogisticRegression(C=.1,max_iter=300),x,ys,
        cv=StratifiedKFold(5,shuffle=True,random_state=42),method='predict_proba')[:,1]
    # Multiple matching resolutions. Each column has its own vocabulary.
    for scale in ('exact','coarse','digits'):
        codes=[]
        offset=0
        for c,v in complete.items():
            if scale=='digits':
                if c=='monthly_income':
                    v=v%100
                elif v.dtype.kind=='f':
                    v=np.rint(v*10).astype(int)%10
                else:
                    continue
            elif scale=='coarse':
                if c=='monthly_income':
                    v=v//500
                elif v.dtype.kind=='f':
                    v=np.floor(v)
            cats=pd.Index(pd.unique(v.iloc[:len(src)]))
            a=cats.get_indexer(v)+1
            codes.append((a+offset).astype('int16'))
            offset+=len(cats)+1
        key=np.column_stack(codes)
        np.save(OUT/f'{scale}.npy',key)
    f=np.empty(n,dtype='int8')
    for k,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(y,y)):
        f[va]=k
    np.testing.assert_array_equal(f,np.load('oof/folds_5skf.npy'))
    np.savez(OUT/'labels.npz',src_y=ys,source_error=ys-prob,y=y,folds=f)


if __name__=='__main__':
    main()
