"""Learn source match effects on OOF margins. No leaderboard-tuned inputs."""
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from build_v33 import report
from compare_v38 import paired
from investigate_v42 import OUT


def sources():
    with np.load(OUT/'labels.npz') as a:
        y,f=a['y'],a['folds']
    with np.load('oof/v38/specialists.npz') as a:
        np.testing.assert_array_equal(a['f'],f)
        np.testing.assert_array_equal(a['y'],y)
        x,ten=a['x'],a['enriched']
    with np.load('oof/v38/raw.npz') as a:
        np.testing.assert_array_equal(a['folds'],f)
        h=a['logits']
    with np.load('oof/v41/data.npz') as a:
        np.testing.assert_array_equal(a['f'],f)
        np.testing.assert_array_equal(a['ids'],pd.read_csv('data/sample_submission.csv').id)
    with np.load('oof/v41/dual/transformer.npz') as a:
        seq=np.column_stack([a['csv_order'],a['driver_order']])
    z=.40*x[:,1]+.44*x[:,2]+.16*x[:,3]
    # The 5-fold inputs are fitted separately from the ten-fold specialist.
    bank=np.column_stack([np.ones(len(z)),z,x-z[:,None],h[:,1:4]-h[:,:1],
                          h[:,4:]-z[:,None],seq-z[:,None]]).astype('f')
    reg=np.r_[0.,1.,np.full(9,60),np.full(13,300),np.full(2,160)]
    return y,f,z,ten,bank,reg


def fit_sets(tree=False):
    y,f,z,ten,bank,reg=sources()
    n=len(y)
    with np.load(OUT/'source.npz') as a:
        x,names=a['x'],a['names']
    assert np.isfinite(x).all()
    if not tree:
        # Evaluate each scale by itself. Negative controls use field patterns
        # independent of the HR labels (local concentration and rarity).
        logit=[i for i,s in enumerate(names) if s.endswith('logodds')]
        err=[i for i,s in enumerate(names) if s.endswith('source_error')]
        geom=[i for i,s in enumerate(names) if i not in logit+err]
        stats=[]
        for scale in ('exact','coarse','digits'):
            for key in ('count','idf'):
                tag=scale+'_'+key
                a=x[:,list(names).index(tag+'_max')]
                stats.append(dict(metric=tag,minimum=a[:n].min(),median=np.median(a[:n]),maximum=a[:n].max()))
        pd.DataFrame(stats).to_csv(OUT/'matches.csv',index=False)
        variants={'reference':([],0),'original_rates':(logit,400000),'original_errors':(err,400000),
                  'concentration':(geom,700000),'all_source':(range(len(names)),900000)}
        for scale in ('exact','coarse','digits'):
            sel=[i for i in err if names[i].startswith(scale)]
            variants[scale+'_residual']=(sel,300000)
        stats={k:x[:n,list(names).index(k)] for k in names if '_idf_0.65_logodds' in k}
        report(y,f,stats).to_csv(OUT/'source_only.csv')
    else:
        with np.load(OUT/'tree.npz') as a,np.load('oof/v40/raw.npz') as prev:
            for h in (a,prev):
                np.testing.assert_array_equal(f,h['f'])
                np.testing.assert_array_equal(y,h['y'])
            baseline,source=prev['pred'][:,:2],a['scores']
        direct=dict(control210=baseline[:,0],control520=baseline[:,1],source210=source[:,0],source520=source[:,1])
        report(y,f,{k:v[:n] for k,v in direct.items()}).to_csv(OUT/'trees.csv')
        x=np.column_stack([source-z[:,None],source-baseline])
        variants={'reference':([],0),'source_tree':([0,1],220),'source_difference':([2,3],220),
                  'source_tree_pair':(range(4),400)}
    if not tree:
        x=np.clip((x-x[:n].mean(0,dtype=float))/np.maximum(1e-6,x[:n].std(0,dtype=float)),-5,5).astype('f')
    a=np.column_stack([bank,x]).astype('f')
    # Joint Newton step for each held-out fold. Reuse sufficient statistics
    # so every feature set uses the same training rows and initial predictor.
    grams,grads=[],[]
    for k in range(5):
        idx=np.flatnonzero(f==k)
        design=a[idx].astype(float)
        p=expit(z[idx])
        grads.append(design.T@(y[idx]-p))
        design*=np.sqrt(p*(1-p))[:,None]
        grams.append(design.T@design)
    g,h=np.array(grads),np.array(grams)
    outputs={}
    for method,(idx,penalty) in variants.items():
        cols=np.r_[np.arange(len(reg)),len(reg)+np.asarray(idx,dtype=int)]
        ridge=np.diag(np.r_[reg,np.full(len(idx),penalty)])
        update=np.zeros(len(z))
        weights=[]
        for k in range(5):
            keep=np.arange(5)!=k
            mat=h[keep].sum(0)[np.ix_(cols,cols)]+ridge
            coef=np.linalg.solve(mat,g[keep].sum(0)[cols])
            w=np.zeros(a.shape[1])
            w[cols]=coef
            weights.append(w)
            va=np.flatnonzero(f==k)
            update[va]=a[va]@w
        update[n:]=a[n:]@np.mean(weights,axis=0)
        outputs[method]=.8*(z+update)+.2*ten
    prefix='augmented' if tree else 'kernel'
    np.savez(OUT/(prefix+'.npz'),**outputs)
    report(y,f,{k:v[:n] for k,v in outputs.items()}).to_csv(OUT/(prefix+'.csv'))
    q={k:paired(y,outputs['reference'][:n],v[:n]) for k,v in outputs.items() if k!='reference'}
    pd.DataFrame(q).T.to_csv(OUT/(prefix+'_uncertainty.csv'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tree',action='store_true')
    with threadpool_limits(limits=3):
        fit_sets(p.parse_args().tree)
