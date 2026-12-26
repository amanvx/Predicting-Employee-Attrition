"""Prepare local files only. No network access or submission calls."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from build_v33 import digest, report
from build_v36 import OUT

DEST = Path("submissions/next")


def write(sample, name, score, prior):
    target = DEST / name
    sample.assign(attrition=expit(score)).to_csv(target, index=False, float_format="%.17g")
    check = pd.read_csv(target, float_precision="round_trip")
    assert check.columns.tolist() == ["id", "attrition"]
    assert len(check) == 299867 and check.id.is_unique and check.id.equals(sample.id)
    assert check.attrition.between(0, 1, inclusive="neither").all()
    np.testing.assert_allclose(check.attrition, expit(score), atol=1e-14)
    ranks = rankdata(check.attrition)
    for old in Path("submissions").glob("submission_v*.csv"):
        assert not np.array_equal(ranks, rankdata(pd.read_csv(old).attrition)), old
    movement = np.abs(ranks - rankdata(prior)).mean()
    print(name, "mean absolute rank movement", round(movement, 2))
    return {"file": name, "sha256": digest(target), "mean_abs_rank_move": movement}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with np.load(OUT/"input.npz") as data:
        x, f, y = data["x"], data["f"], data["y"]
        assert list(data["names"][[0,1,3,8]]) == ["v32","p4","gpt2","judge_fixed"]
        sample = pd.read_csv("data/sample_submission.csv")
        np.testing.assert_array_equal(sample.id, data["ids"])
    np.testing.assert_array_equal(sample.id, pd.read_csv("data/test.csv", usecols=["id"]).id)
    n = len(y)
    with np.load(OUT/"v37.npz") as candidates:
        v34 = candidates["v34"]
        models = {"v34": v34, "field20": candidates["blend_0.20"]}
        for a in ("v34", "expanded", "three_tf"):
            for b in ("ten", "field"):
                models[a+"_"+b] = .8*candidates[a] + .2*candidates[b]
    chosen = models["expanded_ten"]
    # Rebuild the plain training proxy used in v35. The public-only input
    # never enters the validated file, model fitting or the training metrics.
    proxy = .8*(.75*x[:,1] + .25*x[:,0]) + .2*(.70*x[:,3] + .30*x[:,8])
    models["v35_proxy"] = proxy
    models["transfer_proxy"] = (chosen + proxy)/2
    table = report(y, f, {k:v[:n] for k,v in models.items()})
    table.to_csv(OUT/"comparison.csv")
    assert table.loc["expanded_ten", "auc"] > table.loc["v34", "auc"]
    files = [write(sample, "v37_validated.csv", chosen[n:], v34[n:])]
    path = Path("submissions/submission_v35_public.csv")
    assert digest(path) == "698238ea03b3941fa4e433bb25785abe4451441c29f56e77d952235a07ba61e8"
    old = pd.read_csv(path, float_precision="round_trip")
    np.testing.assert_array_equal(old.id, sample.id)
    previous = logit(old.attrition.values)
    transfer = previous + .5 * (chosen[n:] - proxy[n:])
    files.append(write(sample, "v37_public_experiment.csv", transfer, previous))
    pd.DataFrame(files).to_csv(OUT/"manifest.csv", index=False)
    np.savez(OUT/"v37_validated.npz", oof=expit(chosen[:n]), test=expit(chosen[n:]), folds=f)


if __name__ == "__main__":
    main()
