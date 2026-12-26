"""Build an offline Kaggle notebook from the same training and stacking code."""
from pathlib import Path

import nbformat as nb
from v32_banks import ARCHIVES, GTF

src = Path(__file__).resolve().parent


def body(name):
    source = (src / name).read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]
    return source.replace("from v32_banks import pairs, verify_equal", "").strip()


refs = {k: v[0] for k, v in ARCHIVES.items()}
refs["gtf"] = GTF
links = "\n".join(f"- [{s}](https://www.kaggle.com/datasets/{s})" for s in refs.values())
md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
cells = [
    md("""# Employee attrition · five-fold training and stacking

Attach [the competition](https://www.kaggle.com/competitions/playground-series-s6e12/data)
and choose **Run All**. A GPU is optional. Competition data alone produces a boosted
token model. Attach all six datasets below to reproduce the portable ensemble.
It excludes the 20 historical models from the local project. No internet is needed.

""" + links + """

The public inputs are paired out-of-fold and test scores. Credit to Dimitrios
Tsiakoulias, Sofiya Maslennikova, jinusun, goodpjw2008, next2060 (Apache 2.0)
and Vedant Singhal ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The GPT-2 scores are shifted by a prior and combined with the other models.
The fixed GenTF ranks are mapped to the distribution of random-order logits.
Only predictions are read from the attached datasets."""),
    code("""from pathlib import Path
import shutil
import subprocess

ROOT = Path("/kaggle/input")
DATASET_NAMES = """ + repr(refs) + """
def find_input(slug):
    for folder in [ROOT / slug, ROOT / "datasets" / slug, ROOT / slug.split("/")[-1],
                   ROOT / "competitions" / slug]:
        if folder.is_dir():
            return folder
    return None

competition = find_input("playground-series-s6e12")
if competition is None:
    raise FileNotFoundError("Attach the competition in the Input panel")
mounted = {k: find_input(slug) for k, slug in DATASET_NAMES.items()}
missing = [DATASET_NAMES[k] for k, v in mounted.items() if v is None]
device = "cuda" if shutil.which("nvidia-smi") and subprocess.run(
    ["nvidia-smi", "-L"], capture_output=True).returncode == 0 else "cpu"
print("Device", device)
print("Using competition data alone. Missing datasets", missing) if missing else print("Portable stack enabled")"""),
    md("""## 1. Train on the competition rows

Each fold learns additive effects for whole numbers, decimal digits and exact values.
Shallow trees start from these log odds. Fixed training rounds keep the validation
labels out of fitting. The two scores per fold are additive and boosted ROC AUC."""),
    code(body("train_v32_tokens.py")),
    code("""train(competition, Path("oof/v32"), device)
shutil.copyfile("oof/v32/submission_tokens.csv", "submission.csv")"""),
    md("""## 2. Check the public inputs

The loader checks explicit IDs and fold assignments where supplied. Arrays without
IDs rely on the authors' row order. The pooled AUC is checked against manifests
where available. A changed input may require attaching an earlier dataset version."""),
    code(body("v32_banks.py")),
    md("""## 3. Fit the ensemble and write submission.csv

The logistic regression for each held-out fold trains on the other four folds of
base predictions. This is a comparison of existing predictions. Base learners
are shared across folds, so this is not a fully nested validation of the workflow.
The output contains probabilities. Higher ROC AUC is better."""),
    code(body("build_v32.py")),
    code("""DATA, MOUNTS = competition, mounted
if not missing:
    with threadpool_limits(limits=4):
        main("portable")
    shutil.copyfile("submissions/submission_v32_portable.csv", "submission.csv")
    print("Exported portable stack")
else:
    print("Exported boosted token model only")
result = pd.read_csv("submission.csv")
verify_equal(result.id, pd.read_csv(DATA / "sample_submission.csv").id, "submission IDs")
assert result.attrition.between(0, 1).all()
print(result.shape)
print(result.head())"""),
]
book = nb.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}
})
for i, cell in enumerate(cells):
    cell.id = f"attrition-{i}"
    if cell.cell_type == "code":
        compile(cell.source, cell.id, "exec")
nb.validate(book)
nb.write(book, src.parent / "notebooks" / "04_S6E12_v32.ipynb")
