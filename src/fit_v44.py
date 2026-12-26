"""Measure extra survey evidence relative to the saved v43 model."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from build_v33 import report
from surveys_v44 import OUT


def fit():
    with np.load(OUT/'surveys.npz') as a:
        y, f, names, raw = a['y'], a['f'], a['names'], a['features']
    n = len(y)
    with np.load('oof/v43/v43.npz') as a:
        np.testing.assert_array_equal(f,a['folds'])
        z = logit(np.r_[a['oof'],a['test']].astype(float))
    whole = np.flatnonzero(np.char.endswith(names,'_integer'))
    digit = np.flatnonzero(np.char.endswith(names,'_digit'))
    total = raw[:,whole].sum(1)
    exact = total+raw[:,digit].sum(1)
    report(y,f,{'integer':total[:n],'tenths':exact[:n]}).to_csv(OUT/'standalone.csv')
    x = ((raw-raw[:n].mean(0,dtype=float))/raw[:n].std(0,dtype=float)).clip(-5,5)
    # Unusual responses may matter differently in the two tails of predicted risk.
    risk = (2*expit(z)-1)[:,None]
    design = np.column_stack([x,x*risk])
    m = x.shape[1]
    groups = dict(source=np.arange(8), integer=whole, decimal=digit,
                  conditional=np.r_[whole,digit], all_fields=np.arange(m),
                  interactions=np.arange(2*m))
    with np.load(OUT/'pairs.npz') as a:
        np.testing.assert_array_equal(a['y'],y)
        np.testing.assert_array_equal(a['f'],f)
        extra = a['features'].astype(float)
    extra = ((extra-extra[:n].mean(0))/extra[:n].std(0)).clip(-5,5)
    design = np.column_stack([design,extra])
    groups.update(pairwise=2*m+np.arange(3),survey_transfer=2*m+np.arange(3,5),
                  combined=2*m+np.arange(5),ordered=2*m+np.array([0,1,2,5]),
                  unordered=2*m+np.array([1,2,6]))
    # One ridge Newton update with fixed base log-odds. Reuse per-fold
    # sufficient statistics. No fitted offset or global slope adjustment.
    grams,grads = [],[]
    for k in range(5):
        ix = np.flatnonzero(f==k)
        a,p = design[ix],expit(z[ix])
        grads.append(a.T@(y[ix]-p))
        a *= np.sqrt(p*(1-p))[:,None]
        grams.append(a.T@a)
    g,h = np.array(grads),np.array(grams)
    outputs = {'v43':z}
    for label,cols in groups.items():
        penalties = [5000,50000,300000] if label in ('pairwise','ordered','unordered') else [50000,300000]
        for penalty in penalties:
            delta = np.zeros(len(z))
            for k in range(6):
                keep = np.arange(5)!=k
                idx = np.flatnonzero(f==k) if k<5 else np.arange(n,len(z))
                gram = h[keep].sum(0)[np.ix_(cols,cols)]
                reg = penalty*(1 if k<5 else 1.25)*np.eye(len(cols))
                beta = np.linalg.solve(gram+reg,g[keep].sum(0)[cols])
                delta[idx] = design[np.ix_(idx,cols)]@beta
            outputs[f'{label}_{penalty}'] = z+delta
    scores = report(y,f,{k:v[:n] for k,v in outputs.items()})
    scores['wins_vs_v43'] = (scores.iloc[:,1:]>scores.loc['v43'].iloc[1:]).sum(axis=1)
    scores['delta'] = scores.auc-scores.loc['v43','auc']
    scores.to_csv(OUT/'comparison.csv')
    np.savez(OUT/'logits.npz',**outputs)


if __name__=='__main__':
    with threadpool_limits(limits=3):
        fit()
