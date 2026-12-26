"""Use the original data to estimate small field-specific departures from smooth risk."""
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from investigate_v42 import OUT
from build_v33 import report
from compare_v38 import paired


def features(s,y,base):
    # None of the source tables below use synthetic attrition labels.
    n=len(y)
    m=len(s)
    names=list(pd.read_csv('data/train.csv',nrows=1).columns[1:-1])
    digit_names=[c for c,d in pd.read_csv('data/train.csv',nrows=5).dtypes.items()
                 if c=='monthly_income' or d.kind=='f']
    groups={}
    rows=[]
    error=y-expit(base[:n])
    error-=error.mean()
    for res in ('digits','exact','coarse'):
        v=np.load(OUT/f'{res}.npy')
        out=[]
        for c,idx in zip(digit_names if res=='digits' else names,v.T):
            src=idx[:m]
            count=np.bincount(src,minlength=int(idx.max())+1)
            raw=np.bincount(src,s,minlength=len(count))
            # A common pseudocount protects the rare categories.
            effect=raw/(count+30)
            pred=effect[idx[m:]]
            u=pred[:n]-pred[:n].mean()
            prod=u*error
            rows.append(dict(scale=res,field=c,alignment=prod.sum()/max(np.linalg.norm(prod),1.e-10)))
            out.append(pred.astype('f'))
        a=np.column_stack(out)
        if res=='digits':
            groups['suffix']=a[:,1:].sum(axis=1)
            groups['income_end']=a[:,0]
            groups['digit_equal']=(a/np.maximum(a.std(axis=0),.00001)).sum(axis=1)
        else:
            idx=[i for i,c in enumerate(names) if c in digit_names]
            groups[res]=a[:,idx].sum(1)
            if res=='coarse':
                groups['other']=np.delete(a,idx,axis=1).sum(1)
    pd.DataFrame(rows).to_csv(OUT/'field_alignment.csv',index=False)
    with np.load(OUT/'source.npz') as a:
        x=a['x']
        for scale in ('exact','coarse','digits'):
            groups[scale+'_kernel']=x[:,list(a['names']).index(scale+'_idf_0.25_source_error')]
    for name,t in groups.items():
        groups[name]=np.clip((t-t[:n].mean())/max(t[:n].std(),1e-5),-5,5)
    return pd.DataFrame(groups)


def apply(y,f,z,feat,penalty):
    # Estimate the change in rank around the existing clean predictor.
    # Model distinct fold families without re-estimating the tenfold weights.
    n=len(y)
    p=expit(z[:n])
    a=feat.to_numpy(dtype=float)
    out=z.copy()
    weights=[]
    for k in range(5):
        keep=f!=k
        b=a[:n][keep]
        grad=b.T@(y[keep]-p[keep])
        gram=(b.T*(p[keep]*(1-p[keep])))@b
        w=np.linalg.solve(gram+penalty*np.eye(len(grad)),grad)
        va=np.flatnonzero(~keep)
        out[va]+=a[va]@w
        weights.append(w)
    out[n:]+=a[n:]@np.mean(weights,axis=0)
    return out,weights


def main():
    with np.load(OUT/'labels.npz') as a:
        f,y,s=a['folds'],a['y'],a['source_error']
    n=len(y)
    with np.load(OUT/'kernel.npz') as a:
        z=a['reference']
        outputs={'reference':z,'digits_kernel_bank':a['digits_residual']}
    design=features(s,y,z)
    sets={'digits':['digit_equal'],'components':['suffix','income_end'],
          'soft':['digits_kernel'],'combined':['digit_equal','digits_kernel'],
          'source_all':['suffix','income_end','exact','coarse','other'],
          'soft_all':['digits_kernel','exact_kernel','coarse_kernel']}
    detail=[]
    for name,cols in sets.items():
        for reg in (15000,85000):
            key=f'{name}_{reg}'
            out,weights=apply(y,f,z,design[cols],reg)
            outputs[key]=out
            for k,w in enumerate(weights):
                detail.append(dict(method=key,fold=k,**dict(zip(cols,w))))
    pd.DataFrame(detail).to_csv(OUT/'coefficients.csv',index=False)
    table=report(y,f,{k:v[:n] for k,v in outputs.items()})
    table.to_csv(OUT/'transfer.csv')
    np.savez(OUT/'transfer.npz',**outputs)
    ci={k:paired(y,z[:n],v[:n]) for k,v in outputs.items() if k!='reference'}
    pd.DataFrame(ci).T.to_csv(OUT/'intervals.csv')


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
