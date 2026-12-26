"""Encode integer and decimal tokens and prepare two whole-field orderings."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from train_v38 import read_data

OUT = Path('oof/v41')


def prepare():
    data, y = read_data()
    fields, keys, names = {}, [], []
    def add(c, v, suffix=''):
        t, values = pd.factorize(v, sort=True)
        assert t.min() >= 0 and len(values) <= 64
        fields.setdefault(c,[]).append(len(keys))
        names.append(c+suffix)
        keys.append(t.astype('int16'))
    for c,s in data.items():
        if c=='monthly_income':
            add(c,s//400)
            add(c,(s//10)%40,'_within')
            add(c,s%10,'_end')
        elif s.dtype.kind=='f':
            v=np.rint(s.to_numpy()*10).astype(int)
            add(c,v//10)
            add(c,v%10,'_decimal')
        elif c=='commute_minutes':
            add(c,s//2)
            add(c,s%2,'_odd')
        else:
            add(c,s)
    driver=['engagement_score','burnout_score','manager_support_score',
            'work_life_balance_score','overtime_hours_per_week','performance_rating',
            'work_mode','perceived_ai_job_risk','marital_status','age','stock_option_level']
    other=driver+[c for c in data if c not in driver]
    orders=np.array([np.arange(len(keys)),[k for c in other for k in fields[c]]])
    np.testing.assert_array_equal(np.sort(orders[1]),orders[0])
    x=np.column_stack(keys)
    f=np.empty(len(y),dtype='int8')
    for k,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(y,y)):
        f[va]=k
    np.testing.assert_array_equal(f,np.load('oof/folds_5skf.npy'))
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez(OUT/'data.npz',x=x,y=y.astype('int64'),f=f,orders=orders,names=names,
             ids=pd.read_csv('data/test.csv',usecols=['id']).id.to_numpy())
    print(x.shape,names)


if __name__=='__main__':
    prepare()
