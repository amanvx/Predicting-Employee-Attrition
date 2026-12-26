"""Test fixed 10% log-odds additions to the clean v39 ensemble. No uploads."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from compare_v38 import paired


def main():
    out = Path('oof/v40')
    with np.load('oof/v38/specialists.npz') as s:
        y, f, x = s['y'], s['f'], s['x']
        n = len(y)
        other = {'ten_fold':s['enriched'][:n]}
    with np.load(out/'scores.npz') as scores:
        base = scores['v39_clean'][:n]
        other['masked_v40'] = scores['masked520'][:n]
    with np.load('oof/v36/input.npz') as a:
        np.testing.assert_array_equal(a['y'], y)
        np.testing.assert_array_equal(a['f'], f)
        np.testing.assert_array_equal(a['x'], x[:,:9])
        other.update(zip(a['names'], x[:n,:9].T))
        bank = a['m'][:n]
    meta = pd.read_csv('oof/v36/columns.csv')
    for group in ['sequence','tabular','gentf','token_trees_nn','legacy']:
        other[group+'_mean'] = bank[:,meta.group.eq(group).values].mean(axis=1)
    def per_fold(z):
        return np.array([roc_auc_score(y[f==k],z[f==k]) for k in range(5)])
    ref = per_fold(base)
    rows = []
    for name,v in other.items():
        z = .9*base+.1*v
        delta = per_fold(z)-ref
        rows.append(dict(model=name, pooled_auc=roc_auc_score(y,z),
                         **paired(y,base,z), folds_improved=int((delta>0).sum()),
                         **{f'delta_{k}':d for k,d in enumerate(delta)}))
    df = pd.DataFrame(rows).sort_values('auc_delta',ascending=False)
    df.to_csv(out/'complementarity.csv',index=False)
    print('Clean baseline',roc_auc_score(y,base))
    print(df.iloc[:,:7].to_string(index=False))


if __name__=='__main__':
    main()
