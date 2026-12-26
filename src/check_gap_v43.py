"""Bound AUC movement under illustrative random score subsets, without labels."""
import numpy as np
import pandas as pd
from pathlib import Path

OUT=Path('oof/v43')


def compare():
    a=pd.read_csv('submissions/v42/v42_source_transfer.csv',float_precision='round_trip')
    b=pd.read_csv('submissions/v43/v43_pairwise.csv',float_precision='round_trip')
    assert a.id.equals(b.id) and a.attrition.is_unique and b.attrition.is_unique
    n=len(a)
    order0=np.argsort(a.attrition.to_numpy())
    order1=np.argsort(b.attrition.to_numpy())
    prevalence=pd.read_csv('data/train.csv',usecols=['attrition']).attrition.eq('Yes').mean()
    rates=[.10,prevalence,.25]
    rng=np.random.default_rng(430)
    rows=[]
    for fraction in [.10,.20,.30,.50,1.]:
        m=round(n*fraction)
        take=np.zeros(n,bool)
        ranks=np.empty(n,dtype=np.int32)
        idx=np.arange(m,dtype=np.int32)
        for i in range(100 if fraction<1 else 1):
            take.fill(False)
            take[rng.choice(n,m,replace=False)]=True
            ranks[order0[take[order0]]]=idx
            changes=idx-ranks[order1[take[order1]]]
            # AUC difference is the sum of rank changes for positives divided
            # by positive-negative pair count. Even the largest such sum is
            # bounded by half the total absolute displacement since ranks sum
            # to the same number in both files. No label assignment is needed.
            cap=np.abs(changes).sum()/2
            for p in rates:
                pos=round(m*p)
                rows.append(dict(fraction=fraction,prevalence=p,draw=i,upper_bound=cap/(pos*(m-pos))))
    df=pd.DataFrame(rows)
    report=df.groupby(['fraction','prevalence']).upper_bound.agg(['median','max'])
    report.to_csv(OUT/'movement_bounds.csv')
    print(report)
    print('Required gain to tie displayed fifth:',.84566-.83892)


if __name__=='__main__':
    compare()
