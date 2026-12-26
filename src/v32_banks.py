"""Public prediction pairs only. Never run downloaded Python or notebook code."""
import hashlib
import io
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

BASE = Path("data/v32")
ARCHIVES = {
    "fixed": ("vedant26s/s6e12-gpt2-fixed-order-oof",
              "ffd41b51e4f7640aa5a781e7497864f6ef0e7f4d89f69b67a78c586b85493c4d"),
    "judge": ("next2060/s6e12-oof-judge",
              "718c6090f6edcf6967d697fbd2b27ecbb5b1f80fb3d69b830ecb2cf916204b42"),
    "dim": ("dimitriostsiakoulias/s6e12-attrition-oof-test-predictions",
            "1a1f5795b21a5a61ba17fccc2dd8c2c7db2030624a1f028a48f22b7220df7b40"),
    "jin": ("jinusun/s6e12-generative-field-token-oof",
            "cd0929090ecf622a0d4a257c0fa2985dc3d993ce65f24e3d5ff127fba1497a51"),
    "sof": ("superduperspacezebra/s6e12-hier-pvte-bpe-pmi-tabm-oof",
            "e59d1220c166731f920d05f5fc93a7dfb914457f1e5f1f55ab241f65c28b332e"),
}
GTF = "goodpjw2008/s6e12-attrition-series-artifacts"
SEEDS = ["big_s21", "big_s22", "e20_s11", "e20_s12", "e20_s13", "e20_s14"]
GTF_SHA = "3cc63713f67eba22ff37a3dc389f1291e0181c7d0d03d6d5970abaf74f700661"


class Mounted:
    """Kaggle mounts the datasets as directories instead of ZIP files."""
    def __init__(self, path):
        self.path = path

    def read(self, name):
        return (self.path / name).read_bytes()


def archive(name, mounts=None):
    if mounts:
        return nullcontext(Mounted(mounts[name]))
    slug, checksum = ARCHIVES[name]
    path = BASE / name / (slug.split("/")[1] + ".zip")
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != checksum:
            raise ValueError(f"{slug} has changed. Recheck release and fold alignment.")
    return zipfile.ZipFile(path)


def verify_equal(a, b, name):
    if not np.array_equal(a, b):
        raise ValueError(f"Misaligned {name}")


def pairs(ids, y, folds, mounts=None):
    def read(z, name):
        return np.load(io.BytesIO(z.read(name + ".npy")), allow_pickle=False)

    with archive("dim", mounts) as z:
        tr, te = [pd.read_parquet(io.BytesIO(z.read(s + "_predictions.parquet")))
                  for s in ("oof", "test")]
        verify_equal(np.r_[tr.id, te.id], ids, "parquet IDs")
        verify_equal(tr.attrition, y, "parquet labels")
        verify_equal(tr.fold, folds, "parquet folds")
        verify_equal(read(z, "folds"), folds, "archived folds")
        meta = pd.read_csv(io.BytesIO(z.read("members.csv")))
        for row in meta.itertuples():
            name = row.model_id
            group = "sequence" if "r1b" in name else "tabular"
            yield group, name, tr[name].values, te[name].values, True, row.cv_auc

    with archive("sof", mounts) as z:
        meta = pd.read_csv(io.BytesIO(z.read("manifest.csv")))
        for row in meta.query("folds == 5").itertuples():
            name = row.member
            yield ("token_trees_nn", name, read(z, name + "_oof"),
                   read(z, name + "_test"), False, row.oof_auc)

    with archive("jin", mounts) as z:
        for name in ("gen_tf", "gen_tf_s1", "gen_tf_s2", "gen_tf_s3",
                     "gen_tf_e20_s4", "gen_tf_e20_s5", "gen_tf_e30_s6"):
            yield "gentf", name, read(z, name + "_oof"), read(z, name + "_test"), False, None

    root = mounts["gtf"] if mounts else BASE / "gtf"
    digest = hashlib.sha256()
    for seed in sorted(SEEDS):
        for part in ("oof", "test"):
            digest.update((root / f"gtf_{seed}_{part}.npy").read_bytes())
    if digest.hexdigest() != GTF_SHA:
        raise ValueError("GenTF files changed. Verify the dataset release.")
    for seed in SEEDS:
        name = "gtf_" + seed
        o, t = [np.load(root / f"{name}_{s}.npy") for s in ("oof", "test")]
        yield "gentf", name, o, t, False, None

    # Vedant Singhal's fixed-order GPT-2 scores (CC BY 4.0). Shift likelihood
    # ratios by a fixed prior. The fitted intercept absorbs any constant error.
    with archive("fixed", mounts) as z:
        tr, te = [pd.read_parquet(io.BytesIO(z.read(f"gpt2_{s}.parquet")))
                  for s in ("oof", "test")]
        verify_equal(tr.fold, folds, "GPT-2 folds")
        o, t = [a.gpt2_llr.to_numpy() - 1.53 for a in (tr, te)]
        yield "fixed", "gpt2_llr", o, t, False, 0.837029

    with archive("judge", mounts) as z:
        tr, te = [pd.read_csv(io.BytesIO(z.read(f"base_{s}.csv"))) for s in ("oof", "test")]
        verify_equal(np.r_[tr.id, te.id], ids, "judge IDs")
        verify_equal(tr.fold, folds, "judge folds")
        for name in ("glmboost", "realmlp", "gpt2", "gentf_random"):
            yield "judge", name, tr[name].values, te[name].values, True, None
        # The fixed bag is a rank. Map it monotonically to the observed
        # random-order logit distribution within each corresponding split.
        def restore(frame):
            ref = logit(frame.gentf_random.to_numpy().clip(1e-6, 1 - 1e-6))
            ranks = rankdata(frame.gentf_fixed_bag4) - 1
            return np.interp(ranks, np.arange(len(frame)), np.sort(ref))

        o = np.empty(len(y))
        for k in range(5):
            o[folds == k] = restore(tr.loc[folds == k])
        yield "judge", "gentf_fixed_bag4", o, restore(te), False, None


if __name__ == "__main__":
    from kaggle import api

    for key, (slug, _) in ARCHIVES.items():
        api.dataset_download_files(slug, path=str(BASE / key), quiet=False)
        archive(key).close()
    for seed in SEEDS:
        for split in ("oof", "test"):
            api.dataset_download_file(GTF, f"gtf_{seed}_{split}.npy",
                                      path=str(BASE / "gtf"), quiet=False)
