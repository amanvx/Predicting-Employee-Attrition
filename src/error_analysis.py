import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.special import logit, expit
from utils import load_raw, get_folds

train, test, y = load_raw()
p_lgb3 = np.load("oof/lgb_l3_oof.npy")
p_xgb2 = np.load("oof/xgb_d2_oof.npy")
p_lr = np.load("oof/baseline_spline_lr_oof.npy")
p_lgb0 = np.load("oof/baseline_lgb_oof.npy")
p_xgb0 = np.load("oof/baseline_xgb_oof.npy")

print("lgb_l3 :", roc_auc_score(y, p_lgb3))
print("xgb_d2 :", roc_auc_score(y, p_xgb2))
print("50/50 lgb_l3+xgb_d2 (logit):", roc_auc_score(y, expit(0.5 * logit(p_lgb3) + 0.5 * logit(p_xgb2))))
blend_all = expit(0.45 * logit(p_lgb3) + 0.45 * logit(p_xgb2) + 0.10 * logit(p_lr))
print("45/45/10 (+spline_lr)      :", roc_auc_score(y, blend_all))

# Residual analysis
res = y - p_lgb3
print("\n=== Residual mean by work_mode ===")
print(train.assign(res=res).groupby("work_mode")["res"].agg(["count", "mean", "std"]))

print("\n=== Residual mean by job_role (top/bottom 5) ===")
print(train.assign(res=res).groupby("job_role")["res"].mean().sort_values())

print("\n=== Residual correlation with numeric features ===")
num_cols = train.select_dtypes(include=[np.number]).columns.tolist()
corrs = [(c, np.corrcoef(train[c].values, res)[0, 1]) for c in num_cols if c != "id"]
corrs.sort(key=lambda x: -abs(x[1]))
for c, r in corrs[:10]:
    print(f"  {c:30s}: {r:+.6f}")

# Check if any 2-way categoricals have residual bias
print("\n=== Max |residual mean| across 2-way categoricals ===")
cats = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work", "job_level", "performance_rating", "stock_option_level"]
for i in range(len(cats)):
    for j in range(i + 1, len(cats)):
        g = train.assign(res=res).groupby([cats[i], cats[j]])["res"].agg(["count", "mean"])
        g = g[g["count"] >= 100]
        max_abs = g["mean"].abs().max()
        if max_abs > 0.006:
            print(f"  {cats[i]} x {cats[j]}: max|res|={max_abs:.5f}")
