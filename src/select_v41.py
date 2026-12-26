"""Score Transformer ranking adjustments on training proxies, never on Kaggle."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from build_v33 import report
from train_v39 import data
from package_v38 import normal_rank
from package_v39 import directions
from compare_v38 import paired
from eval_v41 import OUT


def shifts(x,old,new,signals):
    # Approximate the nonpublic part of v39 using exactly its original proxies.
    bases,prev=directions(x,old)
    proxy={name:normal_rank(s+.25*prev) for name,s in bases.items()}
    ref=proxy['mix']
    clean=normal_rank(new)-ref
    lim=np.quantile(np.abs(clean),.99)
    clean=clean.clip(-lim,lim)
    # Count votes independently for the two factorisations and two objectives.
    # They share data, so this vote count is a heuristic, not a probability.
    votes=np.stack([normal_rank(s)-ref for s in signals])
    match=(votes*clean>0).mean(axis=0)
    tf=np.median(votes,axis=0)
    cut=np.quantile(abs(tf),.975)
    direct=tf.clip(-cut,cut)
    return proxy,{
        'control':.50*(normal_rank(old)-ref),
        'direct':.04*direct,
        'all_agree':.80*clean*(match==1),
        'vote':clean*(.15+.70*match),
        'hybrid':.55*clean+.02*direct,
    }


def main():
    y,f,x,_,_,_=data()
    n=len(y)
    with np.load('oof/v39/shrinkage.npz') as m:
        old=m['density']
    # Freeze the transformer's input to the stack before comparing public proxies.
    # Pool the two training objectives with equal weights.
    both=[]
    signals=[]
    for stage in ('dual','tuned'):
        with np.load(OUT/stage/'clean.npz') as s:
            both.append(s['order_scores'])
        with np.load(OUT/stage/'transformer.npz') as t:
            signals.extend([t['csv_order'],t['driver_order']])
    new=np.mean(both,axis=0)
    proxy,d=shifts(x[:n],old[:n],new[:n],[s[:n] for s in signals])
    _,test=shifts(x[n:],old[n:],new[n:],[s[n:] for s in signals])
    scores={}
    for k,r in proxy.items():
        scores[k]=r
        for method,delta in d.items():
            scores[k+'_'+method]=r+delta
    results=report(y,f,scores)
    results.to_csv(OUT/'proxy.csv')
    summary=[]
    # Pick from Transformer adjustments by the first three folds only.
    for key in d:
        gains=np.stack([(results.loc[k+'_'+key]-results.loc[k]).values for k in proxy])
        summary.append(dict(method=key,dev=gains[:,1:4].mean(),audit=gains[:,4:].mean(),
                            min_proxy=gains[:,0].min(),positive_folds=int((gains[2,1:]>0).sum()),
                            **paired(y,proxy['mix'],proxy['mix']+d[key])))
    frame=pd.DataFrame(summary).set_index('method').sort_values('dev',ascending=False)
    print(frame.to_string(),flush=True)
    frame.to_csv(OUT/'assessment.csv')
    np.savez(OUT/'adjustments.npz',**test)


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
