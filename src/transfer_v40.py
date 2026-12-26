"""Test ranking changes using only training predictions. No external access."""
import numpy as np
import pandas as pd
from package_v38 import normal_rank
from package_v39 import directions
from train_v40 import OUT
from train_v39 import data, report, paired
from threadpoolctl import threadpool_limits


def trial(x, scores):
    proxy,resid=directions(x,scores['v39_clean'])
    ref={name:normal_rank(v+.25*resid) for name,v in proxy.items()}
    r=ref['mix']
    goal=normal_rank(scores['v39_stack'])-r
    # Matched training contrasts estimate what the reconstructed fields changed.
    def change(t):
        return normal_rank(scores['masked'+t])-normal_rank(scores['raw'+t])
    shift=.65*change('520')+.35*change('210')
    common=np.where(shift*goal>0,np.sign(goal)*np.minimum(abs(shift),abs(goal)),0.)
    weight=.12+.38*(shift*goal>0)
    return ref,dict(masked_only=.15*shift,confirmed=.5*common,
                    uniform=goal*weight.mean(),weighted=goal*weight)


def main():
    y,f,x,_,_,_=data()
    n=len(y)
    with np.load(OUT/'scores.npz') as a:
        full={k:a[k] for k in ['v39_clean','v39_stack','raw210','raw520','masked210','masked520']}
    ref,delta=trial(x[:n],{k:v[:n] for k,v in full.items()})
    results={}
    for name,z in ref.items():
        results[name]=z
        for method,d in delta.items():
            results[name+'_'+method]=z+d
    table=report(y,f,results)
    table.to_csv(OUT/'proxies.csv')
    stat={k:paired(y,ref['mix'],ref['mix']+d) for k,d in delta.items()}
    stat['weight_vs_uniform']=paired(y,ref['mix']+delta['uniform'],ref['mix']+delta['weighted'])
    print(pd.DataFrame(stat).T.to_string(),flush=True)
    pd.DataFrame(stat).T.to_csv(OUT/'proxy_intervals.csv')
    _,test=trial(x[n:],{k:v[n:] for k,v in full.items()})
    np.savez(OUT/'test_shifts.npz',**test)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
