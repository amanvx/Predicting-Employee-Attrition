"""Test pair interactions in the source data after removing main digit effects."""
from itertools import combinations
import numpy as np
import pandas as pd
from surveys_v44 import OUT, load, source_terms


def lookup(codes, err, size, smooth):
    ix = codes[:len(err)]
    sums = np.bincount(ix,weights=err,minlength=size)
    counts = np.bincount(ix,minlength=size)
    return (sums/(counts+smooth))[codes]


def main():
    frame,y,f = load()
    src = pd.read_csv('data/orig/employee_attrition_hr_2026.csv')
    with np.load('oof/v42/labels.npz') as a:
        np.testing.assert_array_equal(a['y'],y)
        e = a['source_error'].astype(float)
    m = len(src)
    d = pd.concat([src[frame.columns],frame],ignore_index=True)
    digits = np.rint(d.select_dtypes(include='float').to_numpy()*10).astype('int16')%10
    # Remove additive effects by ridge regression before building pair tables.
    x = np.eye(10)[digits[:m]].reshape(m,-1)
    noise = e-x@np.linalg.solve(x.T@x+30*np.eye(x.shape[1]),x.T@e)
    adjacent = np.zeros(len(d))
    distant = np.zeros(len(d))
    shared = np.zeros(100)
    counts = np.zeros(100)
    for i,j in combinations(range(digits.shape[1]),2):
        code = digits[:,i]*10+digits[:,j]
        shared += np.bincount(code[:m],weights=noise,minlength=100)
        counts += np.bincount(code[:m],minlength=100)
        response = lookup(code,noise,100,60)
        if j==i+1:
            adjacent += response
        else:
            distant += response
    pooled = sum((shared/(counts+500))[digits[:,i]*10+digits[:,j]]
                 for i,j in combinations(range(digits.shape[1]),2))
    # Compare transfer from rows consistent and inconsistent with the source
    # survey equations. Weight continuously by joint deviation.
    tail = source_terms(d).joint_tail.to_numpy()
    tailerr = e*(tail[:m]-tail[:m].mean())
    weighted = sum(lookup(col,tailerr,10,30) for col in digits.T)
    suffix = sum(lookup(col,e,10,30) for col in digits.T)
    interaction = suffix*(tail-tail[:m].mean())
    # Test longer decimal sequences separately so they can be rejected.
    triple = np.zeros(len(d))
    for i in range(digits.shape[1]-2):
        code = 100*digits[:,i]+10*digits[:,i+1]+digits[:,i+2]
        triple += lookup(code,noise,1000,30)
    # A local pair and the same pair read backwards share support when
    # the source of the signal is repetition independent of ordering.
    symmetric = np.zeros(len(d))
    for a,b in zip(digits.T,digits.T[1:]):
        code = 10*np.minimum(a,b)+np.maximum(a,b)
        symmetric += lookup(code,noise,100,80)
    features = np.column_stack([adjacent,distant,pooled,weighted,interaction,
                                triple,symmetric])[m:]
    assert len(features)==len(frame) and np.isfinite(features).all()
    np.savez(OUT/'pairs.npz',features=features.astype('f'),y=y,f=f)


if __name__=='__main__':
    main()
