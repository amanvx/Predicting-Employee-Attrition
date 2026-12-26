"""Fit complementary ten-fold and five-fold specialists with consistent partitions."""
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from build_v33 import digest, report
from build_v36 import load
from build_v37 import assemble, pair, refit
from train_v38 import OUT

GIRAFFE = "superduperspacezebra/s6e12-giraffe-pure-oof-bank"


def specialist_bank(y, f, ten):
    folder = Path("data/v38")
    path = folder / (GIRAFFE.split("/")[1]+".zip")
    if not path.exists():
        from kaggle import api
        api.dataset_download_files(GIRAFFE, path=str(folder))
    if digest(path) != "cfb8ea6e95af5230bdd9a3259e97ed971ba068d5ba1fc41e7f71892ff439a41a":
        raise ValueError("Check the GIRAFFE archive version")
    with zipfile.ZipFile(path) as z:
        ids = pd.read_csv(z.open("id_fold_map.csv"))
        np.testing.assert_array_equal(ids.id,np.arange(len(y)))
        np.testing.assert_array_equal(ids.fold5,f)
        np.testing.assert_array_equal(ids.fold10,ten)
        meta = pd.read_csv(z.open("manifest.csv")).set_index("stem")
        def group(k, stems):
            out = []
            for stem in stems:
                name = "giraffe_" + stem
                assert meta.loc[name,"split"] == f"skf{k}_seed42"
                a = pair(z, name)
                auc = roc_auc_score(y,a[:len(y)])
                if abs(auc-meta.loc[name,"oof_roc_auc"]) > 3e-6:
                    raise ValueError(name)
                if not np.isfinite(a).all():
                    raise ValueError(name)
                out.append(a)
            return np.column_stack(out)
        five = group(5, ["hybgen1m_fieldllr","adacausal10_fieldllr","recgen_fieldllr"])
        other = group(10, ["clean_glm94","clean_reslgb94","clean_reslgb43",
                           "pure_hierboost_xgb3","pure_hierboost_lgb4","pure_hierboost_cat4"])
        return five, other


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    sample,y,f,x,names,m,meta = load()
    del m
    x5,x10,fields,ten = assemble(y,f,sample.id)
    del fields
    more5,more10 = specialist_bank(y,f,ten)
    # Distinct training partitions must never enter a shared learned fit.
    a = x10.to_numpy()
    prior = .5*a[:,:4].mean(axis=1) + .5*a[:,4:9].mean(axis=1)
    raw = np.column_stack([a,more10])-prior[:,None]
    enriched = refit(y,ten,prior,raw,np.r_[np.full(a.shape[1],120.),np.full(6,220.)])
    # Blend the prior towards the two additional families directly as a control.
    with np.load("oof/v36/v37.npz") as old:
        five, baseline_ten = old["expanded"],old["ten"]
    results = {"previous_ten":baseline_ten, "enriched_ten":enriched,
               "v37":.8*five+.2*baseline_ten, "new_ten_20":.8*five+.2*enriched,
               "new_ten_30":.7*five+.3*enriched, "new_ten_40":.6*five+.4*enriched}
    n = len(y)
    report(y,f,{k:v[:n] for k,v in results.items()}).to_csv(OUT/"ten.csv")
    np.savez(OUT/"specialists.npz",five=five,ten=baseline_ten,enriched=enriched,
             x=np.column_stack([x,x5]),f=f,y=y,more5=more5)


def combine():
    with np.load(OUT/"raw.npz") as r, np.load(OUT/"specialists.npz") as a:
        y, f, x = a["y"],a["f"],a["x"]
        np.testing.assert_array_equal(y,r["y"])
        np.testing.assert_array_equal(f,r["folds"])
        raw = dict(zip(r["names"],r["logits"].T))
        main = raw["main"]
        five, ten, enriched, more5 = a["five"],a["ten"],a["enriched"],a["more5"]
    z = .40*x[:,1] + .44*x[:,2] + .16*x[:,3]
    centered = x-z[:,None]
    penalties = np.r_[np.full(9,60.),np.full(8,300.)]
    old = .8*five + .2*ten
    n = len(y)
    results = {"v37":old,"ten_only_change":.8*five+.2*enriched}
    weights = [raw["bayes"]-main,raw["weak"]-main,raw["strong"]-main,
               raw["compat230"]-z,raw["compat580"]-z]
    for name, other in [
        ("bayes", weights[:3]), ("compat",weights[3:]),
        ("joint",weights), ("generative",list(more5.T-z)),
        ("complete",weights+list(more5.T-z))
    ]:
        data = np.column_stack([centered,*other])
        prior = np.r_[penalties,np.full(len(other),300.)]
        new5 = refit(y,f,z,data,prior)
        results[name] = .80*new5 + .20*enriched
        results[name+"_control"] = .80*new5 + .20*ten
        print(name,roc_auc_score(y,results[name][:n]),flush=True)
    np.savez(OUT/"models.npz",**results)
    report(y,f,{k:v[:n] for k,v in results.items()}).to_csv(OUT/"scores.csv")
    report(y,f,{k:v[:n] for k,v in raw.items()}).to_csv(OUT/"standalone.csv")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare","combine"])
    with threadpool_limits(limits=4):
        {"prepare":prepare,"combine":combine}[parser.parse_args().stage]()
