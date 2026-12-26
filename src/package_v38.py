"""Local-only S6E12 export. Public predictions never enter the validation metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, ndtri
from scipy.stats import rankdata

from build_v33 import digest, report

OUT = Path("oof/v38")
DEST = Path("submissions/v38")
PUBLIC = Path("submissions/submission_v35_public.csv")


def normal_rank(z):
    return ndtri((rankdata(z) - .5) / len(z))


def changes(base, five, ten):
    ref = normal_rank(base)
    d5, d10 = normal_rank(five) - ref, normal_rank(ten) - ref
    # Require agreement on direction, then use the smaller movement.
    majority = np.where(d5*d10 > 0, np.sign(d5)*np.minimum(abs(d5), abs(d10)), 0.)
    return ref, {"consensus": majority, "tenfold": .15*d10}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv("data/sample_submission.csv")
    assert sample.columns.tolist() == ["id", "attrition"]
    assert len(sample) == 299867 and sample.id.is_unique
    np.testing.assert_array_equal(sample.id, pd.read_csv("data/test.csv", usecols=["id"]).id)
    with np.load(OUT/"specialists.npz") as a, np.load(OUT/"models.npz") as models:
        y, f, x, ten = a["y"], a["f"], a["x"], a["enriched"]
        chosen, old = models["joint"], models["v37"]
    n = len(y)
    with np.load("oof/v36/input.npz") as a:
        np.testing.assert_array_equal(a["ids"], sample.id)
        np.testing.assert_array_equal(a["y"], y)
        np.testing.assert_array_equal(a["f"], f)
        np.testing.assert_array_equal(a["names"][[0,1,3,8]], ["v32","p4","gpt2","judge_fixed"])
        np.testing.assert_array_equal(a["x"], x[:,:9])
    proxy = .8*(.75*x[:,1]+.25*x[:,0]) + .2*(.7*x[:,3]+.3*x[:,8])
    five = (chosen-.2*ten)/.8
    ref, delta = changes(proxy[:n], five[:n], ten[:n])
    comparison = report(y, f, {"v37":old[:n], "validated":chosen[:n], "proxy":ref,
                                **{k+"_proxy":ref+d for k,d in delta.items()}})
    comparison.to_csv(OUT/"comparison.csv")
    for k in delta:
        if not (comparison.loc[k+"_proxy"] > comparison.loc["proxy"]).all():
            raise ValueError(f"Reconsider {k} after retraining")
    np.savez(OUT/"v38_validated.npz", oof=expit(chosen[:n]), test=expit(chosen[n:]), folds=f)
    assert digest(PUBLIC) == "698238ea03b3941fa4e433bb25785abe4451441c29f56e77d952235a07ba61e8"
    prior = pd.read_csv(PUBLIC, float_precision="round_trip")
    np.testing.assert_array_equal(prior.id, sample.id)
    _, transfer = changes(proxy[n:], five[n:], ten[n:])
    reference = normal_rank(prior.attrition)
    # Preserve the empirical probability distribution of the public base.
    ordered = np.sort(prior.attrition.to_numpy())
    files = {"validated":expit(chosen[n:])}
    for k, shift in transfer.items():
        files["public_"+k] = ordered[rankdata(reference+shift, method="ordinal")-1]
    ranks = {"v35_public":rankdata(prior.attrition)}
    for path in Path("submissions/next").glob("v37*.csv"):
        ranks[path.stem] = rankdata(pd.read_csv(path, float_precision="round_trip").attrition)
    manifest = []
    for k,p in files.items():
        path = DEST/f"v38_{k}.csv"
        sample.assign(attrition=p).to_csv(path, index=False, float_format="%.17g")
        check = pd.read_csv(path, float_precision="round_trip")
        assert check.columns.equals(sample.columns) and check.id.equals(sample.id)
        assert check.attrition.between(0,1,inclusive="neither").all()
        np.testing.assert_array_equal(check.attrition, p)
        r = rankdata(p)
        for name,prev in ranks.items():
            assert not np.array_equal(r,prev), name
        movement = np.abs(r - ranks["v35_public"])
        ranks[k] = r
        manifest.append(dict(file=path.name,sha256=digest(path),rows=len(p),
                             mean_abs_rank_move_vs_v35=movement.mean(),changed_ranks=(movement>0).sum()))
    frame = pd.DataFrame(manifest)
    frame.to_csv(OUT/"manifest.csv",index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
