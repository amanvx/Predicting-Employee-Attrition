"""Train a causal employee-field Transformer on a GPU. Only NumPy and PyTorch needed."""
import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path('oof/v41')
VOCAB=64


class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm1=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.proj=nn.Linear(d,d,bias=False)
        self.mlp=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.SiLU(),nn.Linear(2*d,d))

    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm1(x)).view(b,t,3,2,d//2).permute(2,0,3,1,4).unbind()
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.proj(a.transpose(1,2).reshape(b,t,d))
        return x+self.mlp(x)


class AttritionTransformer(nn.Module):
    def __init__(self,prior,d,layers):
        super().__init__()
        t=prior.shape[1]
        self.register_buffer('prior',prior)
        self.token=nn.Embedding(t*VOCAB+1,d)
        self.field=nn.Parameter(.35*torch.randn(t,d))
        self.label=nn.Parameter(.12*torch.randn(2,d))
        self.blocks=nn.Sequential(*[Block(d) for _ in range(layers)],nn.LayerNorm(d))
        self.output=nn.Parameter(.025*torch.randn(t,d,VOCAB))

    def forward(self,x,y,order):
        # The target at each position is never visible to its own attention query.
        targets=x.index_select(1,order)
        ids=targets+order*VOCAB
        prefix=F.pad(ids[:,:-1],(1,0),value=self.field.shape[0]*VOCAB)
        u=self.token(prefix)+self.field[order]+self.label[y,None,:]
        h=self.blocks(u)
        logits=torch.bmm(h.transpose(0,1),self.output[order]).transpose(0,1)
        bias=self.prior[:,order][y]
        return logits+bias,targets


def priors(x,y):
    # Smoothed class-conditional unigram offsets fitted inside this training fold.
    out=np.zeros((2,x.shape[1],VOCAB),dtype=np.float32)
    for j in range(x.shape[1]):
        a=np.bincount(y*VOCAB+x[:,j],minlength=2*VOCAB).reshape(2,VOCAB)
        p=a.sum(0)+.05
        a=a+120*p/p.sum()
        out[:,j]=np.log(a/a.sum(1,keepdims=True))
    return torch.from_numpy(out)


def auc(y,s):
    # Fast diagnostic only. Exact AUC with ties is computed by the evaluation script.
    r=np.argsort(np.argsort(s)).astype(float)+1
    n=y.sum()
    return (r[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))


@torch.no_grad()
def predict(model,x,orders,batch):
    model.eval()
    chunks=[]
    for xx in x.split(batch):
        n=len(xx)
        y=torch.arange(2,device=xx.device).repeat_interleave(n)
        result=[]
        for order in orders:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,t=model(xx.repeat(2,1),y,order)
            ll=F.log_softmax(logits.float(),dim=-1).gather(2,t.unsqueeze(2)).squeeze(2)
            result.append((ll[n:]-ll[:n]).index_select(1,order.argsort()))
        chunks.append(torch.stack(result,1))
    return torch.cat(chunks).cpu().numpy()


def run(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    print(torch.cuda.get_device_name(),args,flush=True)
    with np.load(ROOT/'data.npz') as a:
        x,y,f,orders=a['x'],a['y'],a['f'],a['orders']
    device='cuda'
    xx=torch.tensor(x,device=device,dtype=torch.long)
    yy=torch.tensor(y,device=device)
    oo=torch.tensor(orders,device=device)
    batch=args.batch
    start=time.monotonic()
    for k in args.folds:
        dest=ROOT/f'{args.name}_fold{k}.npz'
        if dest.exists():
            with np.load(dest) as prev:
                assert prev['epochs']==args.epochs and prev['dim']==args.dim and prev['layers']==args.layers
            print('Using existing',dest,flush=True)
            continue
        torch.manual_seed(4110+k)
        tr,va=np.flatnonzero(f!=k),np.flatnonzero(f==k)
        train=torch.tensor(tr,device=device)
        model=AttritionTransformer(priors(x[tr],y[tr]),args.dim,args.layers).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.03,fused=True)
        step_count=len(tr)//batch
        print('fold',k,'trainable',sum(p.numel() for p in model.parameters()),flush=True)
        for ep in range(args.epochs):
            model.train()
            t0=time.monotonic()
            idx=train[torch.randperm(len(tr),device=device)]
            running=torch.zeros((),device=device)
            for i,rows in enumerate(idx[:step_count*batch].split(batch)):
                frac=(ep*step_count+i+1)/(args.epochs*step_count)
                rate=.005*min(1.,frac/.08)*(.06+.94*math.cos(math.pi*frac/2)**2)
                opt.param_groups[0]['lr']=rate
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits,t=model(xx[rows],yy[rows],oo[(i+ep)%2])
                    loss=F.cross_entropy(logits.flatten(0,1),t.flatten())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                running+=loss.detach()
            metric=float(running)/step_count
            if not np.isfinite(metric):
                raise RuntimeError('Nonfinite training loss')
            print(k,'epoch',ep+1,'NLL',round(metric,5),'sec',round(time.monotonic()-t0,1),
                  'total',round(time.monotonic()-start),flush=True)
        torch.save(model.state_dict(),ROOT/f'{args.name}_fold{k}.pt')
        fields=predict(model,xx[np.r_[va,np.arange(len(y),len(x))]],oo,batch)
        assert np.isfinite(fields).all()
        print('fold',k,'AUC',auc(y[va],fields[:len(va)].sum(2).mean(1)),flush=True)
        np.savez(dest,fields=fields.astype('float16'),va=va,dim=args.dim,
                 epochs=args.epochs,layers=args.layers)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',nargs='+',type=int,default=list(range(5)))
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--batch',type=int,default=2048)
    parser.add_argument('--dim',type=int,default=32)
    parser.add_argument('--layers',type=int,default=2)
    parser.add_argument('--name',default='dual')
    run(parser.parse_args())
