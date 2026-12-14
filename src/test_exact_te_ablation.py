import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT = Path(".")
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
y = (train["attrition"] == "Yes").astype(np.float64).values
folds = np.load(ROOT / "oof" / "folds_5skf.npy")

# Check monthly_income=6368 in test
print(f"monthly_income=6368 count in train: {(train['monthly_income']==6368).sum()}, in test: {(test['monthly_income']==6368).sum()}")

# Check how much exact OOF TE on integer + 1-dec float columns improves Fold 0 over base features
num_cols = [c for c in train.select_dtypes(include=[np.number]).columns if c != "id"]
cat_cols = [c for c in train.select_dtypes(exclude=[np.number]).columns if c != "attrition"]

X = train.drop(columns=["id", "attrition"]).copy()
for c in cat_cols:
    X[c] = X[c].astype("category")

# Add floor features (our standard staircase)
float_cols = [c for c in num_cols if train[c].dtype == float]
for c in float_cols:
    X[f"{c}_floor"] = np.floor(train[c].values).astype(int)

tr_idx = folds != 0
va_idx = folds == 0

params = dict(
    n_estimators=1500,
    learning_rate=0.04,
    num_leaves=15,
    min_child_samples=100,
    subsample=0.8,
    colsample_bytree=0.7,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

m0 = lgb.LGBMClassifier(**params)
m0.fit(X.iloc[tr_idx], y[tr_idx], eval_set=[(X.iloc[va_idx], y[va_idx])], callbacks=[lgb.early_stopping(50, verbose=False)])
p0 = m0.predict_proba(X.iloc[va_idx])[:, 1]
auc0 = roc_auc_score(y[va_idx], p0)
print(f"Fold 0 Base+Floor LGBM (leaves=15): {auc0:.6f}")

# Now add exact-value OOF TE (computed strictly inside tr_idx using inner 4-fold or out-of-fold) for integer cols
X_te = X.copy()
global_mean = y[tr_idx].mean()
exact_te_cols = ["monthly_income", "commute_minutes", "age", "training_hours", "business_travel_days_per_year"]

# Compute inner-CV OOF TE on tr_idx (using folds 1..4) and full tr_idx->va_idx TE on va_idx
for c in exact_te_cols:
    vals = train[c].values
    te_feat = np.zeros(len(train))
    # Inside tr_idx, use each fold 1..4 as val
    for f in [1, 2, 3, 4]:
        itr = (folds != 0) & (folds != f)
        iva = folds == f
        s = pd.DataFrame({"k": vals[itr], "y": y[itr]}).groupby("k")["y"].agg(["count", "sum"])
        m = (s["sum"] + 15.0 * y[itr].mean()) / (s["count"] + 15.0)
        te_feat[iva] = pd.Series(vals[iva]).map(m).fillna(y[itr].mean()).values
    # For va_idx (fold 0), fit on all tr_idx
    s = pd.DataFrame({"k": vals[tr_idx], "y": y[tr_idx]}).groupby("k")["y"].agg(["count", "sum"])
    m = (s["sum"] + 15.0 * global_mean) / (s["count"] + 15.0)
    te_feat[va_idx] = pd.Series(vals[va_idx]).map(m).fillna(global_mean).values
    X_te[f"{c}_exact_te"] = te_feat

    # Frequency encoding (train+test combined)
    vc = pd.concat([train[c], test[c]]).value_counts()
    X_te[f"{c}_freq"] = train[c].map(vc).values

m1 = lgb.LGBMClassifier(**params)
m1.fit(X_te.iloc[tr_idx], y[tr_idx], eval_set=[(X_te.iloc[va_idx], y[va_idx])], callbacks=[lgb.early_stopping(50, verbose=False)])
p1 = m1.predict_proba(X_te.iloc[va_idx])[:, 1]
auc1 = roc_auc_score(y[va_idx], p1)
print(f"Fold 0 + Exact Int TE & Freq LGBM:   {auc1:.6f} ({auc1 - auc0:+.6f})")
