import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
y = (train["attrition"] == "Yes").astype(np.float64).values
folds = np.load(ROOT / "oof" / "folds_5skf.npy")

# Build discrete representation of all 27 features (floor for floats, exact for ints/cats)
disc = pd.DataFrame(index=train.index)
cols = [c for c in train.columns if c not in ["id", "attrition"]]
for c in cols:
    if train[c].dtype == float:
        disc[c] = np.floor(train[c].values).astype(int).astype(str)
    elif c == "monthly_income":
        # Bin monthly_income into 25 quantiles for 2-way interaction discovery
        disc[c] = pd.qcut(train[c], q=25, labels=False, duplicates="drop").astype(str)
    else:
        disc[c] = train[c].astype(str)

# Compute 2-fold fast OOF TE AUC for every pair (fold 0 vs rest)
tr = folds != 0
va = folds == 0
gmean = y[tr].mean()

already_in_f3 = {
    ("burnout_score", "engagement_score"),
    ("burnout_score", "work_mode"),
    ("engagement_score", "work_mode"),
    ("engagement_score", "manager_support_score"),
    ("burnout_score", "work_life_balance_score"),
    ("work_life_balance_score", "overtime_hours_per_week"),
    ("salary_hike_pct", "years_since_promotion"),
    ("work_mode", "commute_minutes"),
    ("work_mode", "overtime_hours_per_week"),
    ("job_role", "work_mode"),
}

results = []
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        c1, c2 = cols[i], cols[j]
        k = (disc[c1] + "_" + disc[c2]).values
        s = pd.DataFrame({"k": k[tr], "y": y[tr]}).groupby("k")["y"].agg(["count", "sum"])
        m = (s["sum"] + 20.0 * gmean) / (s["count"] + 20.0)
        p = pd.Series(k[va]).map(m).fillna(gmean).values
        auc = roc_auc_score(y[va], p)
        in_f3 = (c1, c2) in already_in_f3 or (c2, c1) in already_in_f3
        results.append((auc, c1, c2, len(s), in_f3))

results.sort(reverse=True)
print("Top 30 2-way pairs by Fold-0 OOF TE AUC:")
for auc, c1, c2, n_cats, in_f3 in results[:30]:
    tag = "[IN F3]" if in_f3 else "[NEW! ]"
    print(f"  {tag} {auc:.6f} | {c1:28s} x {c2:28s} (bins={n_cats})")
