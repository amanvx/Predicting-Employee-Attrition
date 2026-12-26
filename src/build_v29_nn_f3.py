import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit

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

# Family-balanced pool: drop collinear LGBM-PL clones
drop_pl = {"lgb_linear_f3_pl", "lgb_linear_f3_l8_pl", "lgb_linear_f3_l3_pl"}
keep_names = [n for n in oofs if n not in drop_pl]
print(f"v29 Family-Balanced Pool: {len(keep_names)} models")

eps = 1e-6
X_oof = np.column_stack([logit(np.clip(oofs[n], eps, 1 - eps)) for n in keep_names])
X_test = np.column_stack([logit(np.clip(tests[n], eps, 1 - eps)) for n in keep_names])

for C in [0.005, 0.01, 0.02]:
    meta_oof = np.zeros(len(y))
    meta_test = np.zeros(len(test))
    coefs = np.zeros(len(keep_names))
    for fold in range(5):
        tr, va = folds != fold, folds == fold
        lr = LogisticRegression(C=C, max_iter=1000)
        lr.fit(X_oof[tr], y[tr])
        meta_oof[va] = lr.predict_proba(X_oof[va])[:, 1]
        meta_test += lr.predict_proba(X_test)[:, 1] / 5.0
        coefs += lr.coef_[0] / 5.0
    auc = roc_auc_score(y, meta_oof)
    print(f"C={C:<5} -> 5-Fold OOF AUC: {auc:.6f}")
    if C == 0.01:
        best_oof, best_test, best_coefs = meta_oof, meta_test, coefs

print("\nTop 15 positive meta-weights (C=0.01):")
for n, c in sorted(zip(keep_names, best_coefs), key=lambda x: x[1], reverse=True)[:15]:
    print(f"  {n:26s}: {c:+.4f}")

sub_path = ROOT / "submissions" / "final_submission_v29_nn_f3.csv"
pd.DataFrame({"id": test["id"].values, "attrition": np.clip(best_test, 0.0, 1.0)}).to_csv(sub_path, index=False)
pd.DataFrame({"id": test["id"].values, "attrition": np.clip(best_test, 0.0, 1.0)}).to_csv(ROOT / "submissions" / "final_submission.csv", index=False)
print(f"\nSaved -> {sub_path} & submissions/final_submission.csv")
