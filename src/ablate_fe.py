import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds
from features import build_features, add_oof_target_encoding

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)
tr_idx = folds != 0
va_idx = folds == 0

raw_feat_cols = [c for c in test.columns if c != "id"]
raw_cat_cols = [c for c in raw_feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]

# Build full FE
X_tr_all, X_te_all, all_cat_cols, num_cols = build_features(train, test)
extra_cat_cols = [c for c in all_cat_cols if c not in raw_cat_cols]

# Prepare raw-only dataframe
X_raw = train[raw_feat_cols].copy()
for c in raw_cat_cols:
    cats = sorted(X_raw[c].astype(str).unique())
    X_raw[c] = X_raw[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
X_raw["uses_ai_tools_at_work"] = X_raw["uses_ai_tools_at_work"].astype(np.int8)

# Prepare FE without high-card interaction categoricals
X_no_hicard = X_tr_all.drop(columns=extra_cat_cols).copy()
for c in raw_cat_cols:
    cats = sorted(X_no_hicard[c].astype(str).unique())
    X_no_hicard[c] = X_no_hicard[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)

# Separate group_aggs/freq from domain composites
grp_freq_cols = [c for c in X_no_hicard.columns if "_diff_" in c or "_z_" in c or "_freq" in c]
X_domain_only = X_no_hicard.drop(columns=grp_freq_cols).copy()

# Add OOF TE to X_domain_only
X_tr_te, _, te_cols = add_oof_target_encoding(X_tr_all, y, X_te_all, folds, all_cat_cols, smoothing=50.0)
X_domain_plus_te = X_domain_only.copy()
for tc in te_cols:
    X_domain_plus_te[tc] = X_tr_te[tc]

def eval_fold0(X_df, cat_list, name, num_leaves=63, min_child_samples=50, lr=0.05):
    model = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=3000,
        learning_rate=lr, num_leaves=num_leaves,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        min_child_samples=min_child_samples, reg_alpha=1.0, reg_lambda=5.0,
        n_jobs=-1, random_state=42, verbose=-1
    )
    model.fit(
        X_df.iloc[tr_idx], y[tr_idx],
        eval_set=[(X_df.iloc[va_idx], y[va_idx])],
        categorical_feature=cat_list,
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    p = model.predict_proba(X_df.iloc[va_idx])[:, 1]
    auc = roc_auc_score(y[va_idx], p)
    print(f"{name:40s} | iter={model.best_iteration_:4d} | Fold0 AUC={auc:.6f}")

eval_fold0(X_raw, raw_cat_cols, "1. raw (leaves=63)")
eval_fold0(X_domain_only, raw_cat_cols, "2. raw + domain_composites (leaves=63)")
eval_fold0(X_no_hicard, raw_cat_cols, "3. raw + domain + grp_aggs (leaves=63)")
eval_fold0(X_domain_plus_te, raw_cat_cols, "4. raw + domain + OOF_TE (leaves=63)")
eval_fold0(X_raw, raw_cat_cols, "5. raw (leaves=31, mcs=100)", num_leaves=31, min_child_samples=100)
eval_fold0(X_raw, raw_cat_cols, "6. raw (leaves=15, mcs=200)", num_leaves=15, min_child_samples=200)
eval_fold0(X_domain_only, raw_cat_cols, "7. domain_only (leaves=31, mcs=100)", num_leaves=31, min_child_samples=100)
eval_fold0(X_domain_only, raw_cat_cols, "8. domain_only (leaves=15, mcs=200)", num_leaves=15, min_child_samples=200)
