import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit, expit
import lightgbm as lgb

ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
y = (train["attrition"] == "Yes").astype(np.float64).values
folds = np.load(ROOT / "oof" / "folds_5skf.npy")

# Load all OOFs and reproduce v15 logit meta-model out-of-fold
oof_files = sorted((ROOT / "oof").glob("*_oof.npy"))
oofs = {}
for f in oof_files:
    name = f.stem.replace("_oof", "")
    arr = np.load(f)
    if len(arr) == len(y) and not np.isnan(arr).any():
        oofs[name] = arr

names = list(oofs.keys())
eps = 1e-6
X_meta = np.column_stack([logit(np.clip(oofs[n], eps, 1 - eps)) for n in names])
p_v15 = np.zeros(len(y))
for fold in range(5):
    tr, va = folds != fold, folds == fold
    meta = LogisticRegression(C=0.10, max_iter=1000)
    meta.fit(X_meta[tr], y[tr])
    p_v15[va] = meta.predict_proba(X_meta[va])[:, 1]
print(f"Loaded {len(names)} models | v15 OOF AUC: {roc_auc_score(y, p_v15):.6f}")

# Residual analysis
res = y - p_v15
print(f"Residual mean={res.mean():.6f}, std={res.std():.6f}")

# Check if any raw or floor feature correlates with residuals
num_cols = train.select_dtypes(include=[np.number]).columns.drop(["id"])
cat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != "attrition"]

print("\n--- Top feature correlations with residual (y - p_v15) ---")
corrs = {}
for c in num_cols:
    corrs[c] = np.corrcoef(train[c].values, res)[0, 1]
    corrs[f"{c}_floor"] = np.corrcoef(np.floor(train[c].values), res)[0, 1]
    corrs[f"{c}_frac"] = np.corrcoef(train[c].values - np.floor(train[c].values), res)[0, 1]
for c, v in sorted(corrs.items(), key=lambda x: abs(x[1]), reverse=True)[:15]:
    print(f"  {c:35s}: {v:+.6f}")

# Check mean residual by categorical and floor bins
print("\n--- Max absolute mean residual within categories / floor bins (min count 500) ---")
max_res_groups = []
for c in cat_cols:
    g = pd.DataFrame({"g": train[c], "res": res}).groupby("g")["res"].agg(["count", "mean"])
    g = g[g["count"] >= 500]
    if len(g) > 0:
        idx = g["mean"].abs().idxmax()
        max_res_groups.append((f"cat:{c}={idx}", g.loc[idx, "count"], g.loc[idx, "mean"]))

for c in num_cols:
    fl = np.floor(train[c].values)
    g = pd.DataFrame({"g": fl, "res": res}).groupby("g")["res"].agg(["count", "mean"])
    g = g[g["count"] >= 500]
    if len(g) > 0:
        idx = g["mean"].abs().idxmax()
        max_res_groups.append((f"floor:{c}={idx}", g.loc[idx, "count"], g.loc[idx, "mean"]))

for name, cnt, m in sorted(max_res_groups, key=lambda x: abs(x[2]), reverse=True)[:15]:
    print(f"  {name:40s} (n={cnt:6d}): mean_res={m:+.6f}")

# Fit a shallow LightGBM regressor on residuals using raw + floor features to see if any interaction is missed
X_raw = train.drop(columns=["id", "attrition"]).copy()
for c in cat_cols:
    X_raw[c] = X_raw[c].astype("category")
for c in num_cols:
    if train[c].dtype == float:
        X_raw[f"{c}_floor"] = np.floor(train[c].values).astype(int)

tr_idx = folds != 0
va_idx = folds == 0

reg = lgb.LGBMRegressor(
    n_estimators=200,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=200,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
reg.fit(X_raw.iloc[tr_idx], res[tr_idx])
pred_res = reg.predict(X_raw.iloc[va_idx])
base_auc = roc_auc_score(y[va_idx], p_v15[va_idx])
new_auc = roc_auc_score(y[va_idx], p_v15[va_idx] + pred_res)
new_auc_logit = roc_auc_score(y[va_idx], logit(np.clip(p_v15[va_idx], eps, 1 - eps)) + 2.0 * pred_res)
print(f"\nFold 0 base v15 AUC: {base_auc:.6f}")
print(f"Fold 0 + residual LGBM AUC (prob): {new_auc:.6f} ({new_auc - base_auc:+.6f})")
print(f"Fold 0 + residual LGBM AUC (logit): {new_auc_logit:.6f} ({new_auc_logit - base_auc:+.6f})")

imp = pd.Series(reg.feature_importances_, index=X_raw.columns).sort_values(ascending=False).head(15)
print("\nTop residual LGBM feature importances:")
for k, v in imp.items():
    print(f"  {k:35s}: {v}")
