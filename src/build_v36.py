"""Train and compare regularized stacks on cached held-out predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from build_v32 import matrix
from build_v33 import report
from build_v34 import prepare

OUT = Path("oof/v36")


def load():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "input.npz"
    if not path.exists():
        sample, y, f, x, names = prepare()
        m, meta = matrix(np.arange(len(sample) + len(y)), y, f, "full")
        meta.to_csv(OUT / "columns.csv", index=False)
        np.savez(path, x=x, names=names, m=m, y=y, f=f, ids=sample.id.values)
    with np.load(path) as cache:
        x, names, m, y, f, ids = (cache[k] for k in ("x", "names", "m", "y", "f", "ids"))
    sample = pd.read_csv("data/sample_submission.csv")
    np.testing.assert_array_equal(sample.id, ids)
    np.testing.assert_array_equal(f, np.load("oof/folds_5skf.npy"))
    np.testing.assert_array_equal(y, pd.read_csv("data/train.csv", usecols=["attrition"]).attrition.eq("Yes"))
    cols = pd.read_csv(OUT / "columns.csv")
    assert len(cols) == m.shape[1] and list(names[:3]) == ["v32", "p4", "super"]
    return sample, y, f, x, names, m, cols


def stats(z, y, f, features):
    """Accumulate one logistic Newton step per fold in small batches.

    The starting logits are fixed averages, independent of the meta fit.
    The second fit puts extra weight on the dense middle of the score range.
    """
    dim = features.shape[1]
    h = np.zeros((2, 5, dim, dim))
    g = np.zeros((2, 5, dim))
    for k in range(5):
        selected = np.flatnonzero(f == k)
        for ix in np.array_split(selected, 6):
            a = features[ix].astype(float)
            p = expit(z[ix])
            density = np.exp(-0.5 * ((z[ix] + 2.15) / 1.75) ** 2)
            for j, w in enumerate((np.ones_like(p), 0.18 + 1.10 * density)):
                b = a * np.sqrt(w * p * (1 - p))[:, None]
                h[j, k] += b.T @ b
                g[j, k] += a.T @ (w * (y[ix] - p))
    return h, g


def estimate(z, f, features, moments, penalty, idx, which):
    h, g = [v[which] for v in moments]
    w = []
    pred = z.copy()
    for k in range(5):
        keep = np.arange(5) != k
        gram = h[keep].sum(axis=0)[np.ix_(idx, idx)]
        coef = np.linalg.solve(gram + np.diag(penalty[idx]), g[keep].sum(axis=0)[idx])
        full = np.zeros(len(penalty))
        full[idx] = coef
        w.append(full)
        va = np.flatnonzero(f == k)
        pred[va] += features[va] @ full
    pred[len(f):] += features[len(f):] @ np.mean(w, axis=0)
    return pred, np.asarray(w)


def train(sample, y, f, x, names, m, meta):
    # Three distinct stacks anchor a common scale. Additional columns are
    # differences from this center, not standalone copies of the same risk.
    z = x[:, :3].mean(axis=1)
    res = x - z[:, None]
    r = np.tanh((z + 2.) / 1.8)
    design = [np.ones(len(z)), z, *res.T]
    labels = ["intercept", "scale", *names]
    main = len(labels)
    for i, row in meta.iterrows():
        if row.group in ("fixed", "judge"):
            continue
        design.append(m[:, i] - z)
        labels.append(row.member)
    wide = len(labels)
    for j, name in enumerate(names):
        design.extend([r * res[:, j], (r**2 - .35) * res[:, j]])
        labels.extend([name + "_slope", name + "_curve"])
    for group in ("sequence", "gentf", "legacy", "token_trees_nn"):
        d = m[:, meta.group == group] - z[:, None]
        design.extend([d.mean(axis=1)*r, np.std(d, axis=1)])
        labels.extend([group + "_slope", group + "_disagreement"])
    features = np.column_stack([a.astype(np.float32) for a in design])
    del design
    moments = stats(z, y, f, features)
    penalty = np.full(len(labels), 350.)
    penalty[:main] = 60.
    penalty[:2] = (0, 1)
    penalty[main:wide] = 850.
    candidates = {}
    weights = {}
    for name, idx, which in [
        ("ridge", np.arange(main), 0),
        ("density", np.arange(main), 1),
        ("wide", np.arange(wide), 0),
        ("conditional", np.r_[0:main, wide:len(labels)], 0),
        ("combined", np.arange(len(labels)), 0),
        ("combined_density", np.arange(len(labels)), 1),
    ]:
        pred, w = estimate(z, f, features, moments, penalty, idx, which)
        candidates[name] = pred
        weights[name] = w.mean(axis=0)
    candidates["average"] = np.mean(list(candidates.values()), axis=0)
    pd.DataFrame(weights, index=labels).to_csv(OUT / "weights.csv")
    with np.load("oof/v33/v34.npz") as previous:
        np.testing.assert_array_equal(f, previous["folds"])
        base = np.r_[previous["v34"], previous["test"]]
    all_scores = {"v34": base, **candidates}
    metrics = report(y, f, {k: v[:len(y)] for k, v in all_scores.items()})
    metrics.to_csv(OUT / "metrics.csv")
    np.savez(OUT / "predictions.npz", **all_scores)
    return metrics


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        train(*load())
