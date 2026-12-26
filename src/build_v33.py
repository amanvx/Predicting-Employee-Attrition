"""Blend the v32 and Part 4 OOF models, with a separate public-only experiment."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

SRC = Path("data/v33/p4")
OUT = Path("oof/v33")
P4 = "goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-84505/59"
ART = "goodpjw2008/s6e12-attrition-series-artifacts"
PUBLIC = SRC / "submission.csv"
STACK = SRC / "part4_submission_stack_p4.csv"
OOF = SRC / "part4_stack_p4_oof.csv"
V32 = Path("submissions/submission_v32_full.csv")
PINS = {
    PUBLIC: "ffedee408b591c52c7b14b34076426550de4f6a1b82cc7cd28aa13f0672b84c4",
    STACK: "8e116baa232b985f9f219f8b2d82e5ce663006fb7854a0f80eafd783b4c6cc7f",
    OOF: "7cffd03617d3d070b5603805f9ef614a97645f4c9ea833125f6f95136dae6213",
    V32: "d35aad7b965bdf76901e5fcb76549b36d20e38779f23bac92e1d65b49e69bc59",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, ids, column="attrition"):
    if digest(path) != PINS[path]:
        raise ValueError(f"Unexpected version of {path}")
    df = pd.read_csv(path, float_precision="round_trip")
    if not df.id.is_unique or not np.array_equal(ids, df.id):
        raise ValueError(f"ID mismatch in {path}")
    if not df[column].between(0, 1, inclusive="neither").all():
        raise ValueError(f"Invalid probabilities in {path}")
    return logit(df[column].values)


def save(sample, name, z, baseline):
    path = Path("submissions") / f"submission_{name}.csv"
    sample.assign(attrition=expit(z)).to_csv(path, index=False, float_format="%.17g")
    check = pd.read_csv(path, float_precision="round_trip")
    assert check.columns.tolist() == ["id", "attrition"]
    assert check.id.equals(sample.id) and check.id.is_unique and len(check) == 299867
    assert check.attrition.between(0, 1).all() and check.attrition.nunique() > 290000
    np.testing.assert_allclose(check.attrition.values, expit(z), atol=1e-14)
    change = np.abs(rankdata(z) - rankdata(baseline))
    assert change.mean() > 1
    print(path, "mean absolute rank change", round(change.mean(), 1), digest(path))


def inputs():
    sample = pd.read_csv("data/sample_submission.csv")
    tr = pd.read_csv("data/train.csv", usecols=["id", "attrition"])
    assert sample.id.equals(pd.read_csv("data/test.csv", usecols=["id"]).id)
    y = tr.attrition.map({"Yes": 1, "No": 0}).values
    p4 = read(OOF, tr.id, "oof")
    v32 = np.load("oof/v32/stack_full.npz")
    folds = v32["folds"]
    np.testing.assert_array_equal(folds, pd.read_csv(OOF, usecols=["fold_s42"]).fold_s42)
    a, b, public = [read(path, sample.id) for path in (STACK, V32, PUBLIC)]
    return sample, y, folds, p4, logit(v32["full"]), a, b, public


def report(y, folds, scores):
    rows = []
    for key, z in scores.items():
        r = {"model": key, "auc": roc_auc_score(y, z)}
        for k in range(5):
            ix = folds == k
            r[f"fold_{k}"] = roc_auc_score(y[ix], z[ix])
        rows.append(r)
    frame = pd.DataFrame(rows).set_index("model")
    print(frame.to_string(float_format=lambda value: f"{value:.8f}"))
    return frame


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sample, y, folds, p, v, a, b, public = inputs()
    scores = {f"v32_share_{w:.2f}": p + w * (v - p) for w in (0, .25, .4, .5, .75, 1)}
    metrics = report(y, folds, scores)
    metrics.to_csv(OUT / "blend.csv")
    # A conservative adjustment with positive paired improvements in all folds.
    assert (metrics.loc["v32_share_0.25"] > metrics.loc["v32_share_0.00"]).all()
    save(sample, "v33_validated", a + .40 * (b - a), b)
    # The public notebook output is a separate model with no OOF counterpart.
    # Retain its public-specific component while changing its underlying stack.
    save(sample, "v33_public", public + .25 * (b - a), public)


if __name__ == "__main__":
    main()
