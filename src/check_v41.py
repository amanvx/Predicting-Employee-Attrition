"""Verify causal masking, split boundaries and fold-specific label priors on CPU."""
import numpy as np
import torch
from train_v41 import AttritionTransformer, ROOT, priors


@torch.no_grad()
def verify():
    torch.set_num_threads(2)
    with np.load(ROOT/'data.npz') as a:
        x,f,y=a['x'],a['f'],a['y']
        orders=torch.from_numpy(a['orders'])
        assert len(x)==len(y)+len(a['ids'])
    for k in range(5):
        v = np.flatnonzero(f==k)
        p = priors(x[:len(y)][f!=k],y[f!=k])
        for stage in ('dual','tuned'):
            file=ROOT/f'{stage}_fold{k}.pt'
            if not file.exists():
                raise FileNotFoundError(file)
            with np.load(file.with_suffix('.npz')) as scores:
                np.testing.assert_array_equal(v,scores['va'])
            state=torch.load(file,map_location='cpu',weights_only=True)
            torch.testing.assert_close(p,state['prior'],rtol=0,atol=0)
            model=AttritionTransformer(p,32,2)
            model.load_state_dict(state)
            model.eval()
            t=torch.from_numpy(x[v[:12]]).long()
            c=torch.arange(12)%2
            for order in orders:
                old=model(t,c,order)[0]
                for j in (0,1,14,26,40):
                    changed=t.clone()
                    changed[:,order[j:]]=t.roll(1,0)[:,order[j:]]
                    new=model(changed,c,order)[0]
                    torch.testing.assert_close(old[:,:j+1],new[:,:j+1],atol=1.e-5,rtol=1.e-5)
            print(stage,k,'priors, validation IDs and causal attention passed')


if __name__=='__main__':
    verify()
