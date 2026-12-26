"""Evaluate discrete similarity kernels to all 5,000 labeled source rows on GPU."""
from pathlib import Path
import time
import numpy as np
import torch

OUT=Path('oof/v42')


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    device='cuda'
    start=time.monotonic()
    a=np.load(OUT/'labels.npz')
    y=torch.tensor(a['src_y'],device=device,dtype=torch.float32)
    errors=torch.tensor(a['source_error'],device=device,dtype=torch.float32)
    n=len(y)
    labels=torch.stack([y,errors,1-y],dim=1)
    labels=torch.nn.functional.pad(labels,(0,5))
    torch.backends.cuda.matmul.allow_tf32=True
    all_cols=[]
    names=[]
    for scale in ('exact','coarse','digits'):
        codes=torch.tensor(np.load(OUT/f'{scale}.npy'),device=device,dtype=torch.long)
        m=int(codes.max())+1
        counts=torch.bincount(codes[:n].flatten(),minlength=m).float()
        w=torch.log((n+1)/(counts+1)).clamp(.3,6.)/3
        w[counts==0]=0
        m8=(m+7)//8*8
        def embed(idx,weights):
            values=weights[idx].half()
            return torch.zeros(len(idx),m8,dtype=torch.float16,device=device).scatter_(1,idx,values)
        ones=torch.ones_like(w)
        source=embed(codes[:n],ones)
        source_w=embed(codes[:n],w)
        outputs=[]
        for ix,b in enumerate(codes[n:].split(4096)):
            data=embed(b,ones)
            parts=[]
            def add(key,value):
                if ix==0:
                    names.append(scale+'_'+key)
                parts.append(value)
            add('missing',(counts[b]==0).float().sum(1))
            add('rarity',w[b].sum(1))
            for title,bank in [('count',source),('idf',source_w)]:
                s=(data@bank.T).float()
                add(title+'_max',s.amax(1))
                add(title+'_gap',s.amax(1)-s.mean(1))
                for beta in (.25,.65,1.3):
                    # Sum over matched subsets via the product kernel. Use
                    # normalized moments and a label residual from the original data.
                    weights=torch.softmax(beta*s,dim=1)
                    sums=weights@labels
                    key=f'{title}_{beta}_'
                    add(key+'logodds',torch.log(sums[:,0]+1e-5)-torch.log(sums[:,2]+1e-5))
                    add(key+'source_error',sums[:,1])
                    add(key+'concentration',torch.log((weights*weights).sum(1)))
            outputs.append(torch.stack(parts,1))
        all_cols.append(torch.cat(outputs).cpu().numpy())
        print(scale,m,all_cols[-1].shape,round(time.monotonic()-start,1),'sec',flush=True)
    x=np.column_stack(all_cols)
    assert np.isfinite(x).all() and len(names)==x.shape[1]
    np.savez(OUT/'source.npz',x=x,names=names)


if __name__=='__main__':
    run()
