"""Export one checked manual submission and keep clean predictions in the workspace."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata,kendalltau
from build_v33 import digest
from package_v38 import normal_rank
from train_v40 import OUT

DEST=Path('submissions/v40')
PREVIOUS=Path('submissions/v39/v39_public_residual.csv')


def package(method):
    sample=pd.read_csv('data/sample_submission.csv')
    np.testing.assert_array_equal(sample.id,pd.read_csv('data/test.csv',usecols=['id']).id)
    np.testing.assert_array_equal(sample.id,np.arange(699689,999556))
    assert sample.columns.tolist()==['id','attrition']
    if digest(PREVIOUS)!='cfbf7882f7595bd73caf2a1d9b0a36d8bae513b66373be3cf43381ada0719052':
        raise ValueError('v39 file changed')
    prior=pd.read_csv(PREVIOUS,float_precision='round_trip')
    assert prior.id.equals(sample.id)
    DEST.mkdir(parents=True,exist_ok=True)
    files=[]
    def save(name,p):
        target=DEST/name
        sample.assign(attrition=p).to_csv(target,index=False,float_format='%.17g')
        check=pd.read_csv(target,float_precision='round_trip')
        assert check.columns.equals(sample.columns) and check.id.equals(sample.id)
        assert check.id.is_unique and check.attrition.between(0,1,inclusive='neither').all()
        np.testing.assert_array_equal(check.attrition,p)
        ranks=rankdata(p)
        assert not np.array_equal(ranks,rankdata(prior.attrition))
        files.append(dict(file=name,rows=len(p),sha256=digest(target),
                          mean_abs_rank_change=np.mean(abs(ranks-rankdata(prior.attrition))),
                          percent_pairs_reversed=50*(1-kendalltau(p,prior.attrition).statistic)))
    with np.load(OUT/'scores.npz') as a:
        save('v40_masked_model.csv',expit(a['masked520'][699689:]))
        save('v40_clean_stack.csv',expit(a['v39_stack'][699689:]))
    if method!='none':
        stats=pd.read_csv(OUT/'proxies.csv',index_col='model')
        for ref in ('super','mix','p4'):
            diff=stats.loc[ref+'_'+method]-stats.loc[ref]
            if diff.auc<=0 or (diff.iloc[1:]>0).sum()<4:
                raise ValueError('Insufficient support for this correction')
        with np.load(OUT/'test_shifts.npz') as z:
            delta=z[method]
        assert np.isfinite(delta).all() and delta.shape==(len(sample),)
        rank=rankdata(normal_rank(prior.attrition)+delta,method='ordinal')
        save('v40_public_'+method+'.csv',np.sort(prior.attrition)[rank-1])
    frame=pd.DataFrame(files)
    print(frame.to_string(index=False))
    frame.to_csv(OUT/'manifest.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=['none','masked_only','confirmed','weighted'])
    package(parser.parse_args().method)
