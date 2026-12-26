"""A second candidate for private judging, fitted only on training labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from build_v32 import fit
from build_v33 import OOF, STACK, V32, OUT, digest, read, report, save
from v32_banks import archive, verify_equal

SUPER = Path("data/v33/super")
SOURCE = "dariushafshar/s6e12-oof-super-bank"


def prepare():
    sample = pd.read_csv("data/sample_submission.csv")
    tr = pd.read_csv("data/train.csv", usecols=["id", "attrition"])
    verify_equal(sample.id, pd.read_csv("data/test.csv", usecols=["id"]).id, "test")
    verify_equal(np.r_[tr.id, sample.id], np.arange(999556), "row order")
    y = tr.attrition.map({"Yes": 1, "No": 0}).values
    v32 = np.load("oof/v32/stack_full.npz")
    folds = v32["folds"]
    verify_equal(folds, np.load(SUPER / "folds_skf5_seed42.npy"), "Afshar folds")
    verify_equal(folds, pd.read_csv(OOF, usecols=["fold_s42"]).fold_s42, "P4 folds")
    scores = {
        "v32": np.r_[logit(v32["full"]), read(V32, sample.id)],
        "p4": np.r_[read(OOF, tr.id, "oof"), read(STACK, sample.id)],
    }
    wide = []
    for split, sha in [
        ("oof", "b7ed3028059cf7f5c9f596388dec2780dab661e16a2512c9a504abab32a3b089"),
        ("test", "10110998581e5a73cf93c00f5626e47323406fb5f28d429f28dcf133e4931ab4"),
    ]:
        path = SUPER / "stack" / f"stack_{split}_logit.npy"
        if digest(path) != sha:
            raise ValueError(f"Changed file {path}")
        wide.append(np.load(path).reshape(-1))
    scores["super"] = np.concatenate(wide)
    # Newer models postdate the wide stack. Include their individual margins
    # so that changing their weights does not move the older trees as a group.
    import io
    with archive("fixed") as z:
        o, t = [pd.read_parquet(io.BytesIO(z.read(f"gpt2_{s}.parquet"))) for s in ("oof","test")]
        verify_equal(folds, o.fold, "GPT-2")
        scores["gpt2"] = np.r_[o.gpt2_llr, t.gpt2_llr] - 1.53
    with archive("judge") as z:
        o, t = [pd.read_csv(io.BytesIO(z.read(f"base_{s}.csv"))) for s in ("oof","test")]
        verify_equal(folds, o.fold, "GenTF")
        verify_equal(np.r_[o.id, t.id], np.r_[tr.id, sample.id], "GenTF IDs")
        for col in ["gpt2", "gentf_random", "realmlp", "glmboost"]:
            scores["judge_" + col] = logit(np.clip(np.r_[o[col], t[col]], 1e-6, 1 - 1e-6))
        from scipy.stats import rankdata
        def restore(df):
            return np.interp(rankdata(df.gentf_fixed_bag4) - 1, np.arange(len(df)),
                             np.sort(logit(df.gentf_random.clip(1e-6, 1-1e-6))))
        z = np.empty(len(y))
        for k in range(5):
            z[folds == k] = restore(o.loc[folds == k])
        scores["judge_fixed"] = np.r_[z, restore(t)]
    x = np.column_stack(list(scores.values())).astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite score")
    return sample, y, folds, x, list(scores)


def cross_fit(x, y, folds, penalty):
    n = len(y)
    z = np.empty(n)
    design = np.column_stack([np.ones(len(x)), x])
    ws = []
    for k in range(5):
        va = folds == k
        w = fit(design[:n][~va], y[~va], penalty=penalty)
        z[va] = design[:n][va] @ w
        ws.append(w)
    w = np.mean(ws, axis=0)
    return z, design[n:] @ w, w


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sample, y, folds, x, names = prepare()
    n = len(y)
    results = {"v32": x[:n,0], "v33_validated": .4*x[:n,0] + .6*x[:n,1],
               "super": x[:n,2], "three_equal": x[:n,:3].mean(axis=1)}
    # Compare the same fixed regularizer across two feature sets.
    results["three_ridge"] = cross_fit(x[:, :3], y, folds, 60.)[0]
    o, t, w = cross_fit(x, y, folds, 60.)
    results["v34"] = o
    pd.Series(w, index=["intercept"]+names).to_csv(OUT/"v34_weights.csv")
    print(dict(zip(["intercept"]+names, w.round(5).tolist())), flush=True)
    # Re-split only the stacker to check weight stability. Base models stay fixed.
    repeat = []
    for seed in (43, 44):
        f = np.empty_like(folds)
        for k, (_, ix) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(x[:n], y)):
            f[ix] = k
        o2, t2, _ = cross_fit(x, y, f, 60.)
        results[f"meta_{seed}"] = o2
        repeat.append(t2)
    frame = report(y, folds, results)
    frame.to_csv(OUT/"v34_metrics.csv")
    if abs(frame.loc["super","auc"] - .837836) > 2e-6:
        raise ValueError("Super-Bank alignment error")
    np.savez(OUT/"v34.npz", folds=folds, test=t, **results)
    print("Test logit SD of refit differences", [np.std(s-t) for s in repeat])
    save(sample, "v34_validated", t, x[n:,0])


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
