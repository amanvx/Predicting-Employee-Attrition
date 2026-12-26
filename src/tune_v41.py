"""Add direct attrition loss to the pretrained generative Transformer."""
import argparse
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from train_v41 import ROOT, AttritionTransformer, auc, predict


def main(folds,epochs):
    torch.set_num_threads(4)
    start=time.monotonic()
    with np.load(ROOT/'data.npz') as a:
        x=torch.tensor(a['x'],device='cuda',dtype=torch.long)
        y=torch.tensor(a['y'],device='cuda')
        f=a['f']
        oo=torch.tensor(a['orders'],device='cuda')
    n=len(y)
    batch=2048
    for k in folds:
        target=ROOT/f'tuned_fold{k}.npz'
        if target.exists():
            with np.load(target) as prev:
                assert prev['epochs']==epochs
            continue
        torch.manual_seed(4150+k)
        tr=torch.tensor(np.flatnonzero(f!=k),device='cuda')
        va=np.flatnonzero(f==k)
        with np.load(ROOT/f'dual_fold{k}.npz') as prev:
            np.testing.assert_array_equal(prev['va'],va)
            dim,layers=int(prev['dim']),int(prev['layers'])
        state=torch.load(ROOT/f'dual_fold{k}.pt',map_location='cpu',weights_only=True)
        net=AttritionTransformer(state['prior'],dim,layers)
        net.load_state_dict(state)
        net.to('cuda')
        offset=torch.logit(y[tr].float().mean())
        classes=torch.arange(2,device='cuda').repeat_interleave(batch)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.03,fused=True)
        steps=len(tr)//batch
        for ep in range(epochs):
            net.train()
            idx=tr[torch.randperm(len(tr),device='cuda')][:steps*batch]
            total=torch.zeros((),device='cuda')
            for i,ix in enumerate(idx.split(batch)):
                progress=(ep*steps+i+1)/(steps*epochs)
                opt.param_groups[0]['lr']=.0011*(.1+.9*math.cos(progress*math.pi/2)**2)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits,truth=net(x[ix].repeat(2,1),classes,oo[(ep+i)%2])
                    ll=-F.cross_entropy(logits.flatten(0,1),truth.flatten(),reduction='none')
                    ll=ll.view(2,batch,-1).sum(2)
                    label=y[ix]
                    gen=-ll.gather(0,label[None]).mean()/truth.shape[1]
                    binary=F.binary_cross_entropy_with_logits(ll[1]-ll[0]+offset,label.float())
                    loss=gen+.25*binary
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                total+=binary.detach()
            print(k,'tune epoch',ep+1,'loss',round(float(total)/steps,6),'sec',round(time.monotonic()-start),flush=True)
        scores=predict(net,x[np.r_[va,np.arange(n,len(x))]],oo,batch)
        assert np.isfinite(scores).all()
        print('tuned fold',k,'AUC',auc(y[va].cpu().numpy(),scores[:len(va)].sum(2).mean(1)),flush=True)
        torch.save(net.state_dict(),ROOT/f'tuned_fold{k}.pt')
        np.savez(target,fields=scores.astype('float16'),va=va,epochs=epochs)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',type=int,nargs='+',default=list(range(5)))
    parser.add_argument('--epochs',type=int,default=2)
    main(**vars(parser.parse_args()))
