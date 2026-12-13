import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds, save_predictions

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)

feat_cols = [c for c in test.columns if c != "id"]
cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]

for c in cat_cols:
    cats = sorted(train[c].astype(str).unique())
    cat_map = {v: i for i, v in enumerate(cats)}
    train[c] = train[c].astype(str).map(cat_map).astype(np.int32)
    test[c] = test[c].astype(str).map(cat_map).fillna(-1).astype(np.int32)

train["uses_ai_tools_at_work"] = train["uses_ai_tools_at_work"].astype(np.int8)
test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(np.int8)

feature_types = ["c" if c in cat_cols else "q" for c in feat_cols]
X = train[feat_cols].values.astype(np.float32)
X_test = test[feat_cols].values.astype(np.float32)

oof = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)

params = {
    "n_estimators": 10000,
    "learning_rate": 0.03,
    "max_depth": 3,
    "min_child_weight": 167,
    "subsample": 0.9496,
    "colsample_bytree": 0.4484,
    "reg_alpha": 29.15,
    "reg_lambda": 20.84,
    "max_bin": 512,
    "eval_metric": "auc",
    "tree_method": "hist",
    "device": "cuda",
    "enable_categorical": True,
    "feature_types": feature_types,
    "early_stopping_rounds": 300,
    "random_state": 42,
}

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    model = xgb.XGBClassifier(**params)
    model.fit(X[tr_idx], y[tr_idx], eval_set=[(X[va_idx], y[va_idx])], verbose=False)
    oof[va_idx] = model.predict_proba(X[va_idx])[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / 5.0
    fold_auc = roc_auc_score(y[va_idx], oof[va_idx])
    print(f"Fold {fold} | best_iter={model.best_iteration:4d} | AUC={fold_auc:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)

save_predictions("xgb_optuna_gpu", oof, test_preds, test["id"].values, y)
