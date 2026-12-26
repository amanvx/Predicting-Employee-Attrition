"""Class conditional survey distributions with explicit rounding and censoring."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from threadpoolctl import threadpool_limits

OUT = Path('oof/v44')
FIELDS = ['manager_support_score','perceived_ai_job_risk','burnout_score',
          'work_life_balance_score','engagement_score','last_review_score']


def logmass(s, mu, sd, grouped):
    # Score=1 and score=10 include tails of the clipped survey response.
    # A leading integer d represents the ten observations d.0,...,d.9.
    first = np.floor(s) if grouped else s
    last = first + .9 if grouped else s
    lo = np.where(first <= 1, -np.inf, (first-.05-mu)/sd)
    hi = np.where(last >= 10-1e-8, np.inf, (last+.05-mu)/sd)
    mass = np.where(lo>0, ndtr(-lo)-ndtr(-hi), ndtr(hi)-ndtr(lo))
    return np.log(np.maximum(mass, 1e-60))


def source_terms(d):
    # Original HR equations reported at Kaggle discussion 764069.
    ot, comm = d.overtime_hours_per_week.values, d.commute_minutes.values
    burn = (3.4 + .20*ot - .28*d.manager_support_score.values + .015*comm +
            .10*d.perceived_ai_job_risk.values + .4*d.work_mode.eq('Onsite').values)
    bal = 8.4 - .14*ot - .22*d.burnout_score.values - .014*comm
    terms = {}
    for name, mu, sd in [('burnout_score',burn,1.1),('work_life_balance_score',bal,.9)]:
        s = d[name].values
        exact, grouped = [logmass(s,mu,sd,b) for b in [False,True]]
        terms[name+'_surprise'] = -grouped
        terms[name+'_suffix'] = exact-grouped
        terms[name+'_resid'] = ndtri(np.clip(
            np.where(s==1,0,ndtr((s-.05-mu)/sd))+.5*np.exp(exact),1e-8,1-1e-8))
    a,b = terms['burnout_score_resid'],terms['work_life_balance_score_resid']
    terms['joint_error'] = a*b
    terms['joint_tail'] = (a*a+b*b)**.5
    return pd.DataFrame(terms)


def load():
    tr = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    y = tr.pop('attrition').map({'Yes':1,'No':0}).to_numpy()
    d = pd.concat([tr,test],ignore_index=True)
    np.testing.assert_array_equal(d.pop('id'),np.arange(999556))
    f = np.load('oof/folds_5skf.npy')
    np.testing.assert_array_equal(f,np.load('oof/v43/v43.npz')['folds'])
    assert len(f)==len(y) and np.isfinite(y).all()
    return d,y,f


def conditional(d,y,f):
    # A directed factorization of the survey block given non-survey fields.
    # Fit moments by least squares on observed values, then integrate each
    # Gaussian over the observed bins. This is a composite likelihood.
    ctx = d.drop(columns=FIELDS)
    x = pd.get_dummies(ctx,drop_first=True,dtype='float32').to_numpy(dtype='f')
    w = np.column_stack([x,d[FIELDS].to_numpy(dtype='f')])
    n = len(y)
    w = ((w-w[:n].mean(0,dtype=float))/np.maximum(w[:n].std(0,dtype=float),.01)).astype('f')
    w = np.column_stack([np.ones(len(w),'f'),w])
    q = w.shape[1]-len(FIELDS)
    values = d[FIELDS].to_numpy()
    target = np.column_stack([w,values]).astype('f')
    grams = np.empty((5,2,target.shape[1],target.shape[1]))
    for k in range(5):
        for cls in (0,1):
            a = target[np.flatnonzero((f==k)&(y==cls))].astype(float)
            grams[k,cls] = a.T@a
    result = {}
    for j,key in enumerate(FIELDS):
        dim = q+j
        pred = np.empty((len(d),2,2))
        for k in range(6):
            ix = np.flatnonzero(f==k) if k<5 else np.arange(n,len(d))
            xval = w[ix,:dim].astype(float)
            for cls in (0,1):
                g = grams[np.arange(5)!=k,cls].sum(0)
                col = w.shape[1]+j
                a,h = g[:dim,:dim],g[:dim,col]
                beta = np.linalg.solve(a+np.diag(np.r_[0.,np.full(dim-1,80.)]),h)
                sd = np.sqrt((g[col,col]-2*beta@h+beta@a@beta)/g[0,0])
                mu = xval@beta
                for grouped in (0,1):
                    pred[ix,cls,grouped] = logmass(values[ix,j],mu,sd,grouped)
        ratio = pred[:,1]-pred[:,0]
        result[key+'_integer'] = ratio[:,1]
        result[key+'_digit'] = ratio[:,0]-ratio[:,1]
        result[key+'_rarity'] = -pred[:,0,0]
        print('Fitted',key,flush=True)
    return pd.DataFrame(result)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    scores = np.arange(10,101)/10
    for mu in [-1.,3.7,8.,12.]:
        p = np.exp(logmass(scores,mu,.9,False))
        np.testing.assert_allclose(p.sum(),1)
        np.testing.assert_allclose(np.add.reduceat(p,np.arange(0,91,10)),
                                   np.exp(logmass(scores[::10],mu,.9,True)),atol=1e-12)
    d,y,f = load()
    original = pd.read_csv('data/orig/employee_attrition_hr_2026.csv')
    a = source_terms(d)
    pd.DataFrame({'source':source_terms(original).mean(),'train':a.iloc[:len(y)].mean(),
                  'test':a.iloc[len(y):].mean()}).to_csv(OUT/'structure.csv')
    b = conditional(d,y,f)
    x = pd.concat([a,b],axis=1)
    assert np.isfinite(x.values).all()
    np.savez(OUT/'surveys.npz',features=x.to_numpy(dtype='f'),names=np.array(list(x)),y=y,f=f)


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        main()
