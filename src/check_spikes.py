import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
orig = pd.read_csv(ROOT / "data" / "orig" / "employee_attrition_hr_2026.csv")

y = (train["attrition"] == "Yes").astype(np.float64).values
y_orig = (orig["attrition"] == "Yes").astype(np.float64).values

print(f"Train: {train.shape}, Test: {test.shape}, Orig: {orig.shape}")
print(f"Train pos rate: {y.mean():.5f}, Orig pos rate: {y_orig.mean():.5f}")

int_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != "id" and train[c].dtype in [np.int64, np.int32]]
print(f"\nInteger columns ({len(int_cols)}): {int_cols}")

for c in int_cols:
    vc = train[c].value_counts()
    top5 = vc.head(5)
    # Check attrition rate on top 5 most frequent values
    print(f"\n[{c}] nunique_train={train[c].nunique()}, nunique_orig={orig[c].nunique() if c in orig.columns else 'N/A'}")
    for val, cnt in top5.items():
        rate = y[train[c].values == val].mean()
        orig_cnt = (orig[c].values == val).sum() if c in orig.columns else 0
        orig_rate = y_orig[orig[c].values == val].mean() if orig_cnt > 0 else np.nan
        print(f"  val={val:8d} | train_n={cnt:6d} (rate={rate:.4f}) | orig_n={orig_cnt:4d} (rate={orig_rate:.4f})")

# Specifically check monthly_income=6368 and other big-residual values
print("\n--- Checking monthly_income top 15 by count ---")
vc_inc = train["monthly_income"].value_counts().head(15)
for val, cnt in vc_inc.items():
    rate = y[train["monthly_income"].values == val].mean()
    orig_cnt = (orig["monthly_income"].values == val).sum()
    orig_rate = y_orig[orig["monthly_income"].values == val].mean() if orig_cnt > 0 else np.nan
    print(f"  income={val:6d} | train_n={cnt:5d} (rate={rate:.4f}) | orig_n={orig_cnt:3d} (rate={orig_rate:.4f})")

# Check if treating integer cols as categorical OOF TE has huge univariate AUC
folds = np.load(ROOT / "oof" / "folds_5skf.npy")
global_mean = y.mean()
print("\n--- Univariate 5-fold OOF TE AUC of integer columns (smoothing=20) ---")
for c in int_cols:
    oof_te = np.zeros(len(train))
    vals = train[c].values
    for f in range(5):
        tr, va = folds != f, folds == f
        s = pd.DataFrame({"k": vals[tr], "y": y[tr]}).groupby("k")["y"].agg(["count", "sum"])
        te_map = (s["sum"] + 20 * global_mean) / (s["count"] + 20)
        oof_te[va] = pd.Series(vals[va]).map(te_map).fillna(global_mean).values
    print(f"  {c:35s}: OOF TE AUC = {roc_auc_score(y, oof_te):.6f} | raw AUC = {roc_auc_score(y, vals):.6f}")
