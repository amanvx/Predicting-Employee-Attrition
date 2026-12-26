"""Compare the digit kernels against random reassignments of source residuals."""
from pathlib import Path
import numpy as np
import torch

OUT=Path('oof/v42')


@torch.inference_mode()
def main():
    # Keep the source predictors and all competition rows fixed. Back-project
    # the held-out errors onto the original rows to avoid storing a huge kernel.
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    with np.load(OUT/'labels.npz') as a:
        y=a['y']
        residual=a['source_error']
    with np.load(OUT/'kernel.npz') as a:
        z=a['reference'][:len(y)]
    r=y-1/(1+np.exp(-z))
    r-=r.mean()
    n=len(residual)
    codes=torch.tensor(np.load(OUT/'digits.npy')[:n+len(y)],device='cuda',dtype=torch.long)
    m=int(codes.max())+1
    counts=torch.bincount(codes[:n].flatten(),minlength=m).float()
    w=torch.log((n+1)/(counts+1)).clamp(.3,6.)/3
    w[counts==0]=0
    def embed(idx,weights):
        return torch.zeros(len(idx),(m+7)//8*8,dtype=torch.float16,device='cuda').scatter_(1,idx,weights[idx].half())
    ones=torch.ones_like(w)
    banks=[embed(codes[:n],u) for u in (ones,w)]
    v=torch.tensor(r,dtype=torch.float32,device='cuda')
    partial=[]
    for start in range(0,len(r),4096):
        b=embed(codes[n+start:n+start+4096],ones)
        chunk=v[start:start+len(b)]
        values=[]
        for a in banks:
            score=(b@a.T).float()
            for beta in (.25,.65,1.3):
                values.append(chunk@torch.softmax(score*beta,dim=1))
        partial.append(torch.stack(values))
    matrix=torch.stack(partial).double().sum(0).cpu().numpy()
    actual=matrix@residual
    with np.load(OUT/'source.npz') as a:
        ix=[i for i,c in enumerate(a['names']) if c.startswith('digits_') and c.endswith('_source_error')]
        names=a['names'][ix]
        saved=r@a['x'][:len(y),ix]
        np.testing.assert_allclose(actual,saved,rtol=.01,atol=.02)
    rng=np.random.default_rng(421)
    shuffled=np.array([rng.permutation(residual) for _ in range(1999)])@matrix.T
    scale=shuffled.std(0)
    stat=actual/scale
    sim=np.max(np.abs(shuffled/scale),axis=1)
    result=(1+(sim>=np.abs(stat).max()).sum())/(len(sim)+1)
    print(names,stat,'max statistic shuffle fraction',result)
    np.savetxt(OUT/'permutations.csv',np.column_stack([names,stat.astype(str),
               np.repeat(str(result),len(stat))]),delimiter=',',fmt='%s',
               header='feature,standardized_alignment,digit_family_shuffle_fraction',comments='')


if __name__=='__main__':
    main()
