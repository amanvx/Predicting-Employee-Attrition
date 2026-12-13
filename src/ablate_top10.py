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

# 1. Raw baseline at leaves=3, cat_smooth=50
X_raw = train[raw_feat_cols].copy()
for c in raw_cat_cols:
    cats = sorted(X_raw[c].astype(str).unique())
    X_raw[c] = X_raw[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
X_raw["uses_ai_tools_at_work"] = X_raw["uses_ai_tools_at_work"].astype(np.int8)

# 2. Raw + OOF TE (numeric only, no high-card raw cats)
X_tr_all, X_te_all, all_cat_cols, _ = build_features(train, test)
X_tr_te, _, te_cols = add_oof_target_encoding(X_tr_all, y, X_te_all, folds, all_cat_cols, smoothing=50.0)
X_raw_plus_te = X_raw.copy()
for tc in te_cols:
    X_raw_plus_te[tc] = X_tr_te[tc]

# 3. Raw + OOF TE + top4 z-scores
X_raw_te_z = X_raw_plus_te.copy()
for zc in [
    "monthly_income_diff_role_level", "monthly_income_z_role_level",
    "salary_hike_pct_diff_performance_rating", "burnout_minus_engagement",
    "wellbeing_sum", "effective_commute"
]:
    X_raw_te_z[zc] = X_tr_all[zc]

# 4. Raw + Frequency encoding of ALL features (count encoding - classic Kaggle Playground trick!)
X_raw_freq = X_raw.copy()
df_all = pd.concat([train[raw_feat_cols], test[raw_feat_cols]], ignore_index=True)
for c in raw_feat_cols:
    vc = df_all[c].astype(str).value_counts()
    X_raw_freq[f"{c}_cnt"] = train[c].astype(str).map(vc).astype(np.float32)

def eval_f0(X_df, name, **kw):
    params = dict(
        objective="binary", metric="auc", n_estimators=12000,
        learning_rate=0.04, num_leaves=3, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.45, min_child_samples=600, cat_smooth=50.0,
        min_data_per_group=200, reg_alpha=3.0, reg_lambda=40.0,
        n_jobs=-1, random_state=42, verbose=-1
    )
    params.update(kw)
    m = lgb.LGBMClassifier(**params)
    m.fit(
        X_df.iloc[tr_idx], y[tr_idx],
        eval_set=[(X_df.iloc[va_idx], y[va_idx])],
        categorical_feature=raw_cat_cols,
        callbacks=[lgb.early_stopping(250, verbose=False)],
    )
    p = m.predict_proba(X_df.iloc[va_idx])[:, 1]
    print(f"{name:45s} | iter={m.best_iteration_:5d} | Fold0 AUC={roc_auc_score(y[va_idx], p):.6f} | {time.time()-t0:.1f}s", flush=True)

eval_f0(X_raw, "1. raw (leaves=3)")
eval_f0(X_raw_plus_te, "2. raw + OOF_TE (leaves=3)")
eval_f0(X_raw_te_z, "3. raw + OOF_TE + top_z (leaves=3)")
eval_f0(X_raw_freq, "4. raw + count_enc (leaves=3)")
eval_f0(X_raw, "5. raw (leaves=3, extra_trees=True)", extra_trees=True, n_estimators=15000)
