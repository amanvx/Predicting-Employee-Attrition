import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit, expit

ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
y = (train["attrition"] == "Yes").astype(np.float64).values
folds = np.load(ROOT / "oof" / "folds_5skf.npy")

oof_files = sorted((ROOT / "oof").glob("*_oof.npy"))
oofs, tests = {}, {}
for f in oof_files:
    name = f.stem.replace("_oof", "")
    tf = ROOT / "oof" / f"{name}_test.npy"
    if not tf.exists():
        continue
    arr = np.load(f)
    tarr = np.load(tf)
    if len(arr) == len(y) and not np.isnan(arr).any() and not np.isnan(tarr).any():
        oofs[name] = arr
        tests[name] = tarr

# Keep all non-PL models + ONLY the single best PL model per distinct family:
# - xgb_f3_pl_gpu (0.837004)
# - xgb_f3_d4_pl_gpu (0.836984)
# - lgb_linear_f3_l5_pl (0.837092)
# - lgb_f3_l4_pl (0.836827)
# - cat_f3_pl_gpu (0.836805)
drop_pl = {"lgb_linear_f3_pl", "lgb_linear_f3_l8_pl", "lgb_linear_f3_l3_pl"}
keep_names = [n for n in oofs if n not in drop_pl]
print(f"Family-balanced pool: {len(keep_names)} models (dropped collinear LGBM PLs: {sorted(drop_pl & set(oofs))})")

eps = 1e-6
X_oof = np.column_stack([logit(np.clip(oofs[n], eps, 1 - eps)) for n in keep_names])
X_test = np.column_stack([logit(np.clip(tests[n], eps, 1 - eps)) for n in keep_names])

meta_oof = np.zeros(len(y))
meta_test = np.zeros(len(test))
coefs = np.zeros(len(keep_names))
for fold in range(5):
    tr, va = folds != fold, folds == fold
    lr = LogisticRegression(C=0.01, max_iter=1000)
    lr.fit(X_oof[tr], y[tr])
    meta_oof[va] = lr.predict_proba(X_oof[va])[:, 1]
    meta_test += lr.predict_proba(X_test)[:, 1] / 5.0
    coefs += lr.coef_[0] / 5.0

auc = roc_auc_score(y, meta_oof)
print(f"\nFamily-Balanced Logit-Stacking (C=0.01) OOF AUC: {auc:.6f}")
print("Top 10 positive meta-weights:")
for n, c in sorted(zip(keep_names, coefs), key=lambda x: x[1], reverse=True)[:10]:
    print(f"  {n:25s}: {c:+.4f}")

sub_path = ROOT / "submissions" / "final_submission_v28_catpl.csv"
pd.DataFrame({"id": test["id"].values, "attrition": np.clip(meta_test, 0.0, 1.0)}).to_csv(sub_path, index=False)
print(f"Saved -> {sub_path}")
