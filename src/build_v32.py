"""Stack aligned five-fold OOF predictions. Run from the repository root."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from v32_banks import pairs, verify_equal

OUT = Path("oof/v32")
DATA = Path("data")
MOUNTS = None
# Frozen list so future files, especially pseudo-labels, cannot enter by accident.
LOCAL = """
baseline_spline_lr staircase_lr staircase_poly2_lr cat_d2 cat_stair_d2
cat_f3_gpu lgb_linear_f3 lgb_f3_l4 lgb_linear_l4_v2 lgb_l3_v3
xgb_optuna_gpu xgb_f3_gpu xgb_2way_floor_te xgb_stair_gpu
tabm_stair tabm_f3 realmlp_f3 hierglm_parzen hierboost_xgb3 hierboost_cat4
""".split()


def load_columns(ids, y, folds, mode):
    if mode != "portable":
        verify_equal(np.load("oof/folds_5skf.npy"), folds, "legacy folds")
        for name in LOCAL:
            o, t = [np.load(f"oof/{name}_{s}.npy") for s in ("oof", "test")]
            yield "legacy", name, o, t, True, None
    with np.load(OUT / "tokens.npz") as model:
        verify_equal(model["ids"], ids, "token IDs")
        verify_equal(model["folds"], folds, "token folds")
        for i, name in enumerate(["additive", "boosted"]):
            yield "new", name, model["oof"][:, i], model["test"][:, i], True, None
    if mode != "local":
        yield from pairs(ids, y, folds, MOUNTS)


def matrix(ids, y, folds, mode):
    columns, records = [], []
    for group, name, o, t, prob, ref in load_columns(ids, y, folds, mode):
        if o.shape != y.shape or t.shape != (len(ids) - len(y),):
            raise ValueError(f"Invalid shape for {name}")
        x = np.r_[o, t].astype(float)
        if not np.isfinite(x).all() or (prob and (x.min() < 0 or x.max() > 1)):
            raise ValueError(f"Bad inputs for {name}")
        auc = roc_auc_score(y, o)
        if ref is not None and abs(auc - ref) > 2e-6:
            raise ValueError(f"{name} AUC differs from manifest")
        if not 0.82 < auc < 0.84:
            raise ValueError(f"{name} unexpected AUC {auc}, check row order and leakage")
        if prob:
            x = logit(x.clip(1e-6, 1 - 1e-6))
        a, b = x[:len(y)], x[len(y):]
        if abs(a.mean() - b.mean()) > 0.15 or abs(a.std() - b.std()) > 0.15:
            raise ValueError(f"{name} OOF and test scales differ")
        records.append(dict(group=group, member=name, auc=auc))
        columns.append(x.astype(np.float32))
    return np.column_stack(columns), pd.DataFrame(records)


def fit(X, y, penalty=160.0):
    # Ridge logistic regression on raw log odds. Start at the mean logit.
    w = np.full(X.shape[1], 1.0 / (X.shape[1] - 1))
    w[0] = 0
    ridge = np.full(len(w), penalty)
    ridge[0] = 0
    for _ in range(10):
        p = expit(X @ w)
        g = X.T @ (p - y) + ridge * w
        B = X * np.sqrt(p * (1 - p))[:, None]
        step = np.linalg.solve(B.T @ B + np.diag(ridge), g)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            return w
    raise RuntimeError("Stacker did not converge")


def stack(X, y, folds):
    oof = np.empty(len(y))
    weights = []
    for k in range(5):
        va = folds == k
        w = fit(X[:len(y)][~va].astype(float), y[~va])
        oof[va] = X[:len(y)][va] @ w
        weights.append(w)
    coef = np.mean(weights, axis=0)
    return oof, X[len(y):] @ coef, coef


def evaluate(name, y, folds, scores):
    auc = roc_auc_score(y, scores)
    by_fold = [roc_auc_score(y[folds == k], scores[folds == k]) for k in range(5)]
    print(f"{name:18} {auc:.8f}", np.round(by_fold, 7), flush=True)
    return dict(model=name, auc=auc, **{f"fold_{i}": v for i, v in enumerate(by_fold)})


def save(sample, name, scores):
    path = Path("submissions") / f"submission_v32_{name}.csv"
    path.parent.mkdir(exist_ok=True)
    sample.assign(attrition=expit(scores)).to_csv(path, index=False)
    check = pd.read_csv(path)
    verify_equal(check.columns, ["id", "attrition"], "CSV columns")
    verify_equal(check.id, sample.id, "CSV IDs")
    if not check.id.is_unique or not check.attrition.between(0, 1).all():
        raise ValueError("Invalid CSV")


def main(mode):
    tr = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
    te = pd.read_csv(DATA / "test.csv", usecols=["id"])
    sample = pd.read_csv(DATA / "sample_submission.csv")
    verify_equal(te.id, sample.id, "sample IDs")
    ids = np.r_[tr.id, te.id]
    verify_equal(ids, np.arange(999556), "canonical S6E12 order")
    y = tr.attrition.map({"Yes": 1, "No": 0}).to_numpy()
    folds = np.empty(len(y), dtype=np.int8)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[va] = k
    X, meta = matrix(ids, y, folds, mode)
    print(meta.groupby("group").auc.agg(["size", "max"]), flush=True)
    sets = {}
    if mode != "portable":
        sets["legacy"] = meta.group.eq("legacy")
        sets["local"] = meta.group.isin(["legacy", "new"])
    if mode != "local":
        sets["no_sequence"] = ~meta.group.isin(["gentf", "sequence", "fixed", "judge"])
        sets["initial"] = ~meta.group.isin(["fixed", "judge"])
        sets["with_gpt2"] = ~meta.group.eq("judge")
        sets["portable"] = ~meta.group.eq("legacy")
    if mode == "full":
        sets["full"] = np.ones(len(meta), dtype=bool)
    metrics, predictions = [], {}
    for name, mask in sets.items():
        design = np.column_stack([np.ones(len(ids), dtype=np.float32), X[:, mask]])
        o, t, w = stack(design, y, folds)
        predictions[name] = expit(o)
        metrics.append(evaluate(name, y, folds, o))
        meta.loc[mask, name + "_weight"] = w[1:]
        if name in ("local", "portable", "full"):
            save(sample, name, t)
        del design
    meta.to_csv(OUT / f"members_{mode}.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / f"metrics_{mode}.csv", index=False)
    np.savez(OUT / f"stack_{mode}.npz", folds=folds, **predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local", "portable", "full"], default="full")
    with threadpool_limits(limits=4):
        main(parser.parse_args().mode)
