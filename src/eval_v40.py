"""Compare the new features to matched controls and the strongest existing stack."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from train_v39 import data, updates, report, paired
from train_v40 import OUT
from build_v37 import refit


def benchmark():
    y,f,x,ten,base,_ = data()
    with np.load('oof/v39/shrinkage.npz') as v:
        old=v['density']
    five=(old-.2*ten)/.8
    return y,f,x,ten,base,old,five


def curves():
    y,f,_,_,_,old,five=benchmark()
    n=len(y)
    r=np.load(OUT/'reconstruction.npy').reshape(len(old),-1,4)
    mu,e=r[:,:,0],r[:,:,1]
    sets={
        'masked': r.reshape(len(old),-1).copy(),
        'tails':np.column_stack([np.tanh(2*e),e.clip(-2,2)**2,
                                 mu*np.tanh(e),np.tanh(mu)*abs(e),np.tanh(mu*e)])
    }
    res={'v39_clean':old}
    for name,design in sets.items():
        penalties=[100000,500000,2000000]
        shifts=updates(y,f,five,design,penalties)
        for idx,reg in enumerate(penalties):
            res[f'{name}_{reg}']=old+.8*shifts[:,idx]
    report(y,f,{k:v[:n] for k,v in res.items()}).to_csv(OUT/'curves.csv')
    np.savez(OUT/'curves.npz',**res)


def evaluate():
    y,f,x,ten,base,old,five=benchmark()
    n=len(y)
    with np.load(OUT/'raw.npz') as a:
        np.testing.assert_array_equal(a['f'],f)
        np.testing.assert_array_equal(a['y'],y)
        p=a['pred']
    names=['raw210','raw520','masked210','masked520']
    scores=dict(zip(names,p.T))
    scores.update(v38=base,v39_clean=old)
    z=.4*x[:,1]+.44*x[:,2]+.16*x[:,3]
    with np.load('oof/v38/raw.npz') as a:
        h=a['logits']
    bank=np.column_stack([x-z[:,None],h[:,1:4]-h[:,:1],h[:,4:]-z[:,None]])
    # Both arms have the same raw attributes, seed and training schedule.
    delta=p[:,2:]-p[:,:2]
    for name,extra in [('control',p[:,:2]-z[:,None]),('masked',p[:,2:]-z[:,None]),
                       ('difference',delta),('joint',np.column_stack([p[:,:2]-z[:,None],delta]))]:
        a=np.column_stack([bank,extra])
        reg=np.r_[np.full(9,60),np.full(13,300),np.full(extra.shape[1],200)]
        scores['stack_'+name]=.8*refit(y,f,z,a,reg)+.2*ten
    scores['v39_shift']=old+.10*delta.mean(axis=1)
    scores['v39_stack']=old+(scores['stack_joint']-base)
    np.savez(OUT/'scores.npz',**scores)
    table=report(y,f,{k:v[:n] for k,v in scores.items()})
    table.to_csv(OUT/'scores.csv')
    contrasts=[('raw210','masked210'),('raw520','masked520'),
               ('stack_control','stack_joint'),('v38','stack_masked'),('v38','stack_joint'),
               ('v39_clean','v39_stack'),('v39_clean','v39_shift')]
    pd.DataFrame({a+' to '+b:paired(y,scores[a][:n],scores[b][:n]) for a,b in contrasts}).T.to_csv(OUT/'paired.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['curves','evaluate'])
    with threadpool_limits(limits=3):
        {'curves':curves,'evaluate':evaluate}[parser.parse_args().stage]()
