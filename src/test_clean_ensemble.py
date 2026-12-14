import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit, expit
from scipy.optimize import minimize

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

eps = 1e-6
clean_names = [n for n in oofs if not n.endswith("_pl") and "_pl_" not in n]
pl_names = [n for n in oofs if n not in clean_names]
print(f"Clean (non-PL) models: {len(clean_names)} | PL models: {len(pl_names)}")

# 1. Clean non-PL LogReg(C=0.01) ensemble (zero PL leakage)
X_clean_oof = np.column_stack([logit(np.clip(oofs[n], eps, 1 - eps)) for n in clean_names])
X_clean_test = np.column_stack([logit(np.clip(tests[n], eps, 1 - eps)) for n in clean_names])

clean_oof = np.zeros(len(y))
clean_test = np.zeros(len(test))
for fold in range(5):
    tr, va = folds != fold, folds == fold
    lr = LogisticRegression(C=0.01, max_iter=1000)
    lr.fit(X_clean_oof[tr], y[tr])
    clean_oof[va] = lr.predict_proba(X_clean_oof[va])[:, 1]
    clean_test += lr.predict_proba(X_clean_test)[:, 1] / 5.0

print(f"Clean non-PL Ensemble OOF AUC: {roc_auc_score(y, clean_oof):.6f}")

# 2. Check non-negative (convex) logit blend of:
#    - clean_oof (all 44 non-PL models including TabM, CatBoost F3, XGB F3, LGBM F3)
#    - xgb_f3_pl_gpu (best XGB PL)
#    - lgb_linear_f3_l5_pl (best LGBM PL)
#    - lgb_f3_l4_pl (best std LGBM PL)
#    - tabm_stair (diverse NN)
# Instead of letting unconstrained LogReg put -0.25 on clean models, use fixed balanced convex weights
components = [
    ("clean_44", clean_oof, clean_test, 0.45),
    ("xgb_f3_pl_gpu", oofs["xgb_f3_pl_gpu"], tests["xgb_f3_pl_gpu"], 0.25),
    ("lgb_linear_f3_l5_pl", oofs["lgb_linear_f3_l5_pl"], tests["lgb_linear_f3_l5_pl"], 0.20),
    ("tabm_stair", oofs["tabm_stair"], tests["tabm_stair"], 0.10),
]

blend_oof_logit = np.zeros(len(y))
blend_test_logit = np.zeros(len(test))
for name, o, t, w in components:
    print(f"  {name:24s}: w={w:.2f} | OOF AUC={roc_auc_score(y, o):.6f}")
    blend_oof_logit += w * logit(np.clip(o, eps, 1 - eps))
    blend_test_logit += w * logit(np.clip(t, eps, 1 - eps))

blend_oof = expit(blend_oof_logit)
blend_test = expit(blend_test_logit)
print(f"\nBalanced Clean+PL Convex Ensemble OOF AUC: {roc_auc_score(y, blend_oof):.6f}")

sub_path = ROOT / "submissions" / "final_submission_v26_balanced.csv"
pd.DataFrame({"id": test["id"].values, "attrition": np.clip(blend_test, 0.0, 1.0)}).to_csv(sub_path, index=False)
print(f"Saved -> {sub_path}")
