"""Token compatibility model and empirical Bayes interaction estimates for S6E12."""
import argparse
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from train_v32_tokens import tokenize, fit_margin

OUT = Path("oof/v38")


def read_data():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    y = train.pop("attrition").map({"No": 0., "Yes": 1.}).to_numpy()
    ids = np.r_[train.pop("id"), test.pop("id")]
    np.testing.assert_array_equal(ids, np.arange(999556))
    if not np.isfinite(y).all():
        raise ValueError("Missing labels")
    data = pd.concat([train, test], ignore_index=True)
    return data, y


def blocks(data):
    # Field-specific integer codes. Prevent decimal digits and income suffixes
    # from being confused with the ordinal parts of the same fields.
    main, suffix = {}, {}
    for c, v in data.items():
        if v.dtype.kind == "f":
            t = np.rint(10 * v.values).astype(np.int32)
            main[c], suffix[c] = t // 10, t % 10
        elif c == "monthly_income":
            div = np.where(v.values >= 10000, 100, 10)
            main[c] = (v.values // div).astype(np.int32)
            suffix[c] = (v.values % div).astype(np.int32)
        else:
            main[c] = pd.factorize(v, sort=True)[0].astype(np.int32)
    return main, suffix


def compatibility(main, suffix):
    """Measure how well the other fields predict each token, with no labels."""
    # Leave the row itself out of each count. All train/test features form an
    # unlabeled corpus. Extreme low-count cells shrink towards independence.
    cols = list(main) + list(suffix)
    vals = list(main.values()) + list(suffix.values())
    counts = [np.bincount(x).astype(float) for x in vals]
    n = len(vals[0])
    card = [len(v) for v in counts]
    score = np.zeros((len(vals), n), dtype=np.float32)
    drivers = {"burnout_score", "engagement_score", "work_life_balance_score",
               "manager_support_score", "work_mode", "overtime_hours_per_week"}
    near = {k: np.zeros(n, dtype=np.float32) for k in sorted(drivers)}
    rare = np.zeros(n, dtype=np.float32)
    for i, j in combinations(range(len(vals)), 2):
        if cols[i] == cols[j]:
            continue
        key = vals[i] * card[j] + vals[j]
        observed = np.bincount(key, minlength=card[i]*card[j]).astype(float)
        expected = np.outer(counts[i]-1, counts[j]-1).ravel() / (n-1)
        table = np.log((np.maximum(0,observed-1)+12)/(np.maximum(expected,0)+12))
        lift = np.clip(table, -3.0, 3.0).astype(np.float32)[key]
        score[i] += lift
        score[j] += lift
        np.minimum(rare, lift, out=rare)
        for k in (i, j):
            if k < len(main) and cols[k] in near:
                near[cols[k]] += np.abs(lift)
    return np.vstack([score, *near.values(), rare, score.min(0), score.max(0),
                      score[:len(main)].sum(0), score[len(main):].sum(0)])


def pair_features(main, train_ix, target, margin):
    """Cross-field interactions after subtracting the fitted main effects.

    Marginalize row and column terms out of the pair gradient. This prevents
    many pair tables from counting the same first-order residual repeatedly.
    Approximate the between-cell variance by a positive-part moment estimate.
    """
    p = expit(margin[train_ix].astype(float))
    g, h = target - p, p*(1-p)
    names = list(main)
    keys = list(main.values())
    card = [int(k.max())+1 for k in keys]
    train = [k[train_ix] for k in keys]
    out = np.zeros((3,len(margin)), np.float32)
    examples = []
    for i, j in combinations(range(len(keys)), 2):
        if card[i]*card[j] > 5000:
            continue
        key = train[i]*card[j]+train[j]
        shape = (card[i],card[j])
        grad, info = (np.bincount(key, w, minlength=card[i]*card[j]).reshape(shape)
                      for w in (g,h))
        for _ in range(3):
            for axis in (0,1):
                grad -= info * grad.sum(axis,keepdims=True)/(1e-7+info.sum(axis,keepdims=True))
        # Reduce the estimated degrees of freedom for fixed row/column terms.
        var = info.copy()
        for axis in (0,1):
            var *= 1-info/(1e-6+info.sum(axis,keepdims=True))
        mass = np.square(var).sum()+1e-8
        excess = (grad**2-var).sum()
        noise = np.sqrt(2*mass)
        tau = np.clip((excess-1.5*noise)/mass, 0, .012)
        k = keys[i]*card[j]+keys[j]
        weak = (grad/(info+4000)).ravel().astype(np.float32)[k]
        out[0] += weak
        if tau > 0:
            effect = (grad/(info+1/tau)).ravel().astype(np.float32)[k]
            out[1] += effect
            if excess > 4*noise:
                out[2] += effect
            examples.append((names[i],names[j],excess/noise,tau))
    return out, examples


def run(device):
    OUT.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    data, y = read_data()
    n = len(y)
    main, suffix = blocks(data)
    fields, penalties = tokenize(data)
    compat = compatibility(main, suffix)
    print("Built compatibility features", compat.shape, round(time.monotonic()-start,1), flush=True)
    x = np.vstack([*fields, compat]).T.copy().astype(np.float32)
    del compat, data
    splits = StratifiedKFold(5, shuffle=True, random_state=42)
    results = np.zeros((len(x),6), np.float64)
    folds = np.empty(n,np.int8)
    for k,(tr,va) in enumerate(splits.split(y,y)):
        folds[va] = k
        margin = fit_margin(fields, penalties, tr, y[tr])
        effects, pairs = pair_features(main,tr,y[tr],margin)
        pd.DataFrame(pairs,columns=["a","b","z","variance"]).to_csv(OUT/f"pairs{k}.csv",index=False)
        idx = np.r_[va,np.arange(n,len(x))]
        z = margin[idx]
        e = effects[:,idx]
        # Pair gradients use training labels. They are scored directly on
        # unseen rows and never passed to a second training stage.
        pred = [z, z+e[0], z+e[1], z+e[2]]
        params = dict(objective="binary:logistic", device=device, tree_method="hist",
                      eta=.055, max_depth=3, colsample_bytree=.55, reg_lambda=120,
                      reg_alpha=12, min_child_weight=360, subsample=.92, max_bin=256,
                      seed=381+k, nthread=6)
        learn = xgb.DMatrix(x[tr], label=y[tr], base_margin=margin[tr], nthread=6)
        val = xgb.DMatrix(x[idx], base_margin=z, nthread=6)
        model = xgb.train(params,learn,num_boost_round=580)
        for end in (230,580):
            pred.append(model.predict(val,iteration_range=(0,end),output_margin=True))
        score = np.column_stack(pred)
        results[va] = score[:len(va)]
        results[n:] += score[len(va):]/5
        print("fold",k,"selected",len(pairs),"auc",np.round(
            [roc_auc_score(y[va],s) for s in results[va].T],7),
            "seconds",round(time.monotonic()-start,1),flush=True)
    np.testing.assert_array_equal(folds, np.load("oof/folds_5skf.npy"))
    np.savez(OUT/"raw.npz",y=y,folds=folds,logits=results,
             names=["main","weak","bayes","strong","compat230","compat580"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    run(parser.parse_args().device)
