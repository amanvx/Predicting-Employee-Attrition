"""Compare a fixed-order blend on held-out rows before a public-only transfer."""
import numpy as np
from build_v33 import OUT, PUBLIC, read, report, save
from build_v34 import prepare


def main():
    sample, y, folds, x, names = prepare()
    pred = dict(zip(names, x.T))
    base = .75 * pred["p4"] + .25 * pred["v32"]
    fixed = .70 * pred["gpt2"] + .30 * pred["judge_fixed"]
    change = fixed - base
    n = len(y)
    scores = {w: base[:n] + w * change[:n] for w in (0, .1, .2, .3, .4)}
    metrics = report(y, folds, scores)
    OUT.mkdir(exist_ok=True, parents=True)
    metrics.to_csv(OUT / "v35_proxy.csv")
    if not (metrics.loc[.2] > metrics.loc[0]).all():
        raise ValueError("Adjustment did not improve all five folds")
    # Only the change above was evaluated locally. The public predictions
    # below have no matching held-out training predictions.
    public = read(PUBLIC, sample.id) + .25 * (pred["v32"][n:] - pred["p4"][n:])
    save(sample, "v35_public", public + .20 * change[n:], public)


if __name__ == "__main__":
    main()
