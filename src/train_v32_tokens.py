"""Five held-out folds, no external files or target encoders required."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def tokenize(frame):
    # The integer portion and the last digit can have very different effects.
    fields, penalties = [], []

    def add(values, penalty):
        codes, _ = pd.factorize(values, sort=True)
        if codes.min() < 0:
            raise ValueError("Unexpected missing token")
        fields.append(codes.astype(np.int32))
        penalties.append(penalty)

    for name, col in frame.items():
        if name == "monthly_income":
            prefix = np.where(col >= 10000, col // 100, col // 10)
            add(col // 500, 120)
            add(prefix, 180)
            add(col - prefix * np.where(col >= 10000, 100, 10), 400)
            add(col, 220)
        elif col.dtype.kind == "f":
            v = np.rint(col.to_numpy() * 10).astype(int)
            add(v // 10, 20)
            add(v % 10, 350)
            add(v, 550)
        else:
            add(col, 90 if col.nunique() > 20 else 35)
    return fields, penalties


def fit_margin(fields, penalties, tr, target):
    """Penalized logistic backfitting with one Newton update per field."""
    groups = [f[tr] for f in fields]
    weights = [np.zeros(f.max() + 1) for f in fields]
    bias = logit(target.mean())
    z = np.full(len(tr), bias)
    for _ in range(8):
        p = expit(z)
        step = (target - p).sum() / (p * (1 - p)).sum()
        bias += step
        z += step
        for group, w, l2 in zip(groups, weights, penalties):
            p = expit(z)
            g = np.bincount(group, target - p, minlength=len(w))
            h = np.bincount(group, p * (1 - p), minlength=len(w))
            update = 0.85 * (g - l2 * w) / (h + l2)
            w += update
            z += update[group]
    margin = np.full(len(fields[0]), bias)
    for f, w in zip(fields, weights):
        margin += w[f]
    return margin.astype(np.float32)


def train(data, out, device):
    train = pd.read_csv(data / "train.csv")
    test = pd.read_csv(data / "test.csv")
    y = train.pop("attrition").eq("Yes").to_numpy(dtype=float)
    n = len(y)
    ids = np.r_[train.pop("id"), test.pop("id")]
    fields, penalties = tokenize(pd.concat([train, test], ignore_index=True))
    X = np.column_stack(fields).astype(np.float32)
    oof = np.zeros((n, 2))
    pred = np.zeros((len(test), 2))
    folds = np.empty(n, dtype=np.int8)
    split = StratifiedKFold(5, shuffle=True, random_state=42)
    for k, (tr, va) in enumerate(split.split(y, y)):
        folds[va] = k
        margin = fit_margin(fields, penalties, tr, y[tr])
        idx = np.r_[va, np.arange(n, len(ids))]
        dtrain = xgb.DMatrix(X[tr], label=y[tr], base_margin=margin[tr], nthread=6)
        dval = xgb.DMatrix(X[idx], base_margin=margin[idx], nthread=6)
        # Fixed rounds keep validation labels completely out of the fit.
        params = dict(objective="binary:logistic", device=device, tree_method="hist",
                      max_bin=512, eta=0.06, max_depth=3, min_child_weight=320,
                      reg_lambda=80, reg_alpha=9, colsample_bytree=0.58,
                      subsample=0.92, nthread=6, seed=432 + k)
        model = xgb.train(params, dtrain, num_boost_round=540)
        scores = np.column_stack([expit(margin[idx]), model.predict(dval)])
        oof[va] = scores[:len(va)]
        pred += scores[len(va):] / 5
        print("fold", k, [round(roc_auc_score(y[va], v), 7) for v in oof[va].T], flush=True)
    print("OOF AUC (additive, boosted)", [roc_auc_score(y, v) for v in oof.T])
    out.mkdir(exist_ok=True, parents=True)
    np.savez(out / "tokens.npz", ids=ids, folds=folds, oof=oof, test=pred)
    sample = pd.read_csv(data / "sample_submission.csv")
    if not np.array_equal(sample.id, ids[n:]) or not np.isfinite(pred).all():
        raise ValueError("Check sample alignment and predictions")
    sample["attrition"] = pred[:, 1]
    sample.to_csv(out / "submission_tokens.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("oof/v32"))
    train(**vars(parser.parse_args()))
