import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit

ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
y = (train["attrition"] == "Yes").astype(np.float64).values
folds = np.load(ROOT / "oof" / "folds_5skf.npy")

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
p_v19 = np.zeros(len(y))
for fold in range(5):
    tr, va = folds != fold, folds == fold
    meta = LogisticRegression(C=0.01, max_iter=1000)
    meta.fit(X_meta[tr], y[tr])
    p_v19[va] = meta.predict_proba(X_meta[va])[:, 1]

print(f"v19 ({len(names)} models) OOF AUC: {roc_auc_score(y, p_v19):.6f}")
res = y - p_v19

num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != "id"]
cat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != "attrition"]

print("\n--- Max abs mean residual by exact column value (min count 400) ---")
hits = []
for c in cat_cols + num_cols:
    g = pd.DataFrame({"k": train[c].values, "res": res}).groupby("k")["res"].agg(["count", "mean"])
    g = g[g["count"] >= 400]
    if len(g) > 0:
        idx = g["mean"].abs().idxmax()
        hits.append((f"{c}={idx}", int(g.loc[idx, "count"]), float(g.loc[idx, "mean"])))

for name, cnt, m in sorted(hits, key=lambda x: abs(x[2]), reverse=True)[:15]:
    print(f"  {name:45s} (n={cnt:6d}): mean_res={m:+.6f}")

# Check 2-way categorical/floor pairs with largest residual
print("\n--- Checking 2-way pairs for residual pockets (min count 400) ---")
top_cols = ["job_role", "work_mode", "department", "performance_rating", "job_level", "marital_status", "commute_minutes"]
pair_hits = []
for i in range(len(top_cols)):
    for j in range(i + 1, len(top_cols)):
        c1, c2 = top_cols[i], top_cols[j]
        k = train[c1].astype(str) + "_" + train[c2].astype(str)
        g = pd.DataFrame({"k": k, "res": res}).groupby("k")["res"].agg(["count", "mean"])
        g = g[g["count"] >= 400]
        if len(g) > 0:
            idx = g["mean"].abs().idxmax()
            pair_hits.append((f"{c1}x{c2}:{idx}", int(g.loc[idx, "count"]), float(g.loc[idx, "mean"])))

for name, cnt, m in sorted(pair_hits, key=lambda x: abs(x[2]), reverse=True)[:12]:
    print(f"  {name:55s} (n={cnt:6d}): mean_res={m:+.6f}")
