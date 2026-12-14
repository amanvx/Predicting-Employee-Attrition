import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds, save_predictions
from features import build_features, add_oof_target_encoding

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)

print("Building engineered features for XGBoost...")
X_tr, X_te, cat_cols, num_cols = build_features(train, test)
X_tr, X_te, te_cols = add_oof_target_encoding(X_tr, y, X_te, folds, cat_cols, smoothing=20.0)

for c in cat_cols:
    cats = sorted(X_tr[c].astype(str).unique())
    cat_map = {v: i for i, v in enumerate(cats)}
    X_tr[c] = X_tr[c].astype(str).map(cat_map).astype(np.int32)
    X_te[c] = X_te[c].astype(str).map(cat_map).fillna(-1).astype(np.int32)

feat_names = list(X_tr.columns)
feature_types = ["c" if c in cat_cols else "q" for c in feat_names]

X_tr_np = X_tr.values.astype(np.float32)
X_te_np = X_te.values.astype(np.float32)

oof = np.zeros(len(X_tr_np), dtype=np.float64)
test_preds = np.zeros(len(X_te_np), dtype=np.float64)

params = {
    "n_estimators": 4000,
    "learning_rate": 0.03,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 20,
    "reg_alpha": 2.0,
    "reg_lambda": 10.0,
    "eval_metric": "auc",
    "tree_method": "hist",
    "enable_categorical": True,
    "feature_types": feature_types,
    "early_stopping_rounds": 150,
    "n_jobs": -1,
    "random_state": 42,
}

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_tr_np[tr_idx], y[tr_idx],
        eval_set=[(X_tr_np[va_idx], y[va_idx])],
        verbose=False,
    )
    oof[va_idx] = model.predict_proba(X_tr_np[va_idx])[:, 1]
    test_preds += model.predict_proba(X_te_np)[:, 1] / 5.0
    fold_auc = roc_auc_score(y[va_idx], oof[va_idx])
    print(f"Fold {fold} | best_iter={model.best_iteration:4d} | AUC={fold_auc:.6f} | elapsed={time.time()-t0:.1f}s")

save_predictions("fe_xgb_v1", oof, test_preds, test["id"].values, y)
