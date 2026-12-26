"""Compare fresh five-fold models and a separately trained ten-fold stack."""
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from build_v33 import report
from build_v36 import OUT, load
from v32_banks import archive


SOURCES = {
    "samet": ("sametsssx/s6e12-oof-bank-glmboost-token-te",
              "1d2227e160fd9e464a9a14d5ee1ed6e605d101512164709e32e61747566bcf76"),
    "sarath": ("sarath02003/s6e12-oof-test-5-diverse-models",
               "523170defbc6de214fdebbd12208a13386df7cb41eb94f5cb61fa4557b61e310"),
    "man": ("manmandeai/s6e12-employee-attrition-oof-and-test-predictions",
            "a289240a009f6fcb907dd726e21b74c9f2f7133cd4d397eb31dd943c88d5b42c"),
}


def bank(key):
    slug, sha = SOURCES[key]
    root = Path("data/v36") / key
    path = root / (slug.split("/")[1] + ".zip")
    if not path.exists():
        from kaggle import api
        api.dataset_download_files(slug, path=str(root))
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Release changed for {slug}")
    return zipfile.ZipFile(path)


def pair(z, name):
    return np.concatenate([np.load(io.BytesIO(z.read(f"{name}_{part}.npy")))
                           for part in ("oof", "test")]).astype(np.float32)


def assemble(y, folds, ids):
    n = len(y)
    ten = np.empty_like(folds)
    for k, (_, va) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)):
        ten[va] = k
    x5, x10 = {}, {}
    with bank("man") as z:
        a, b = [pd.read_parquet(io.BytesIO(z.read(f"S6E12-Dataset/{s}/predictions.parquet")))
                for s in ("oof", "test")]
        np.testing.assert_array_equal(a.fold_id - 1, folds)
        np.testing.assert_array_equal(a.id, np.arange(n))
        np.testing.assert_array_equal(b.id, ids)
        for col in ["gentf_large_four", "gentf_small_single", "gentf_large_single"]:
            x5[col] = logit(np.r_[a[col], b[col]].clip(1e-6, 1-1e-6))
    with bank("sarath") as z:
        a, b = [pd.read_csv(z.open(f"{s}_s6e12_5models.csv")) for s in ("oof","test")]
        np.testing.assert_array_equal(a.fold, folds)
        np.testing.assert_array_equal(a.attrition, y)
        np.testing.assert_array_equal(a.id, np.arange(n))
        np.testing.assert_array_equal(b.id, ids)
        for col in b.drop(columns="id"):
            x5[col] = np.r_[a[col], b[col]]
    with bank("samet") as z:
        split = pd.read_csv(z.open("folds.csv"))
        np.testing.assert_array_equal(split.id, np.arange(n))
        np.testing.assert_array_equal(split.fold, folds)
        np.testing.assert_array_equal(split.fold10, ten)
        for name in ("fo10_csv","fo10_driver","fo10_perm","fo10_rev"):
            x10[name] = pair(z, name) - 1.53
        fields = pair(z, "fo10_tokllr")
        assert fields.shape == (n+len(ids),39)
    with archive("sof") as z:
        for row in pd.read_csv(z.open("manifest.csv")).query("folds == 10").itertuples():
            p = pair(z, row.member)
            if abs(roc_auc_score(y, p[:n]) - row.oof_auc) > 2e-6:
                raise ValueError(row.member)
            x10[row.member] = p
    for col, a in {**x5, **x10}.items():
        if not np.isfinite(a).all() or abs(a[:n].mean()-a[n:].mean()) > .08:
            raise ValueError(col)
    return pd.DataFrame(x5), pd.DataFrame(x10), fields, ten


def refit(y, folds, z, residuals, prior):
    """Solve ridge logistic updates around a fixed base for each held-out fold."""
    from scipy.special import expit
    a = np.column_stack([np.ones(len(z)), z, residuals]).astype(np.float32)
    reg = np.r_[0., 1., prior]
    out = z.copy().astype(float)
    weights = []
    for k in np.unique(folds):
        train, valid = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        X = a[train].astype(float)
        w = np.zeros(a.shape[1])
        for _ in range(4):
            p = expit(z[train]+X@w)
            h = X * np.sqrt(p*(1-p))[:, None]
            diff = np.linalg.solve(h.T@h + np.diag(reg), X.T@(y[train]-p) - reg*w)
            w += diff
            if np.abs(diff).max() < 1e-6:
                break
        out[valid] += a[valid]@w
        weights.append(w)
    out[len(y):] += a[len(y):]@np.mean(weights,axis=0)
    return out


def main():
    sample, y, f, x, names, features, _meta = load()
    del features
    x5, x10, fields, ten = assemble(y, f, sample.id)
    n = len(y)
    with np.load(OUT/"predictions.npz") as old:
        base = old["v34"]
    results = {"v34":base}
    z = x[:,1]*.40 + x[:,2]*.44 + x[:,3]*.16
    for name, num in [("large_four", 1), ("three_tf", 3), ("expanded", 8)]:
        scores = np.column_stack([x, x5.iloc[:,:num]])
        results[name] = refit(y, f, z, scores-z[:,None], np.r_[np.full(9,60.),np.full(num,300.)])
        print(name, roc_auc_score(y,results[name][:n]),flush=True)
    # Fit the ten-fold models solely with their own partition. Never use a
    # ten-fold column in a five-fold coefficient fit, or vice versa.
    a = x10.values
    z10 = .5*a[:,:4].mean(axis=1) + .5*a[:,4:9].mean(axis=1)
    raw = a-z10[:,None]
    results["ten"] = refit(y, ten, z10, raw, np.full(a.shape[1], 120.))
    print("ten",roc_auc_score(y,results["ten"][:n]), flush=True)
    results["field"] = refit(y, ten, z10, np.column_stack([raw, fields]),
                            np.r_[np.full(a.shape[1],120.),np.full(fields.shape[1],600.)])
    # The two families only meet at prediction time, with fixed blend ratios.
    five = (results["three_tf"] + base)/2
    for amount in (.05,.10,.20,.30):
        results[f"blend_{amount:.2f}"] = five + amount*(results["field"]-five)
    np.savez(OUT/"v37.npz", **results)
    report(y, f, {k:v[:n] for k,v in results.items()}).to_csv(OUT/"v37.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
