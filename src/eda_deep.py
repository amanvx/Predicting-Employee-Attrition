import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = (train["attrition"] == "Yes").astype(int)

# 1. Check id vs target
train["id_decile"] = pd.qcut(train["id"], 10, labels=False)
print("=== Target mean by id decile ===")
print(train.groupby("id_decile")["attrition"].apply(lambda s: (s == "Yes").mean()))
print(f"id univariate AUC: {roc_auc_score(y, train['id']):.5f}")

# 2. Univariate AUC for numeric features
feat_cols = [c for c in test.columns if c != "id"]
num_cols = train[feat_cols].select_dtypes(include=[np.number, "bool"]).columns.tolist()
cat_cols = [c for c in feat_cols if c not in num_cols]

print("\n=== Univariate ROC AUC (numeric/bool) ===")
aucs = []
for c in num_cols:
    vals = train[c].astype(float)
    auc = roc_auc_score(y, vals)
    aucs.append((c, auc, max(auc, 1 - auc), np.corrcoef(vals, y)[0, 1]))
aucs.sort(key=lambda x: -x[2])
for c, auc, abs_auc, corr in aucs:
    print(f"  {c:32s} | AUC={auc:.5f} (|AUC|={abs_auc:.5f}) | corr={corr:+.5f}")

# 3. Check domain relationships / anomalies
print("\n=== Domain checks ===")
print("total_working_years < years_at_company:", (train["total_working_years"] < train["years_at_company"]).mean())
print("years_at_company < years_since_promotion:", (train["years_at_company"] < train["years_since_promotion"]).mean())
print("age - total_working_years min/p01/median/max:",
      np.quantile(train["age"] - train["total_working_years"], [0, 0.01, 0.5, 0.99, 1.0]))
print("monthly_income by job_level:")
print(train.groupby("job_level")["monthly_income"].agg(["min", "mean", "median", "max", "std"]))

# 4. Adversarial validation (train vs test) using a quick XGBoost on subsample
print("\n=== Adversarial Validation (Train vs Test) ===")
tr_sub = train[feat_cols].sample(n=50000, random_state=42).copy()
te_sub = test[feat_cols].sample(n=50000, random_state=42).copy()
tr_sub["is_test"] = 0
te_sub["is_test"] = 1
adv = pd.concat([tr_sub, te_sub], ignore_index=True)
for c in cat_cols:
    adv[c] = adv[c].astype(str).astype("category")
adv["uses_ai_tools_at_work"] = adv["uses_ai_tools_at_work"].astype(int)
X_adv = adv[feat_cols].copy()
for c in cat_cols:
    X_adv[c] = X_adv[c].cat.codes
y_adv = adv["is_test"].values

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
oof_adv = np.zeros(len(adv))
for tr_idx, va_idx in skf.split(X_adv, y_adv):
    clf = xgb.XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        tree_method="hist", n_jobs=-1, random_state=42
    )
    clf.fit(X_adv.iloc[tr_idx], y_adv[tr_idx])
    oof_adv[va_idx] = clf.predict_proba(X_adv.iloc[va_idx])[:, 1]
print(f"Adversarial AUC: {roc_auc_score(y_adv, oof_adv):.5f}")
