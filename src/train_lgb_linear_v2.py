import time
import numpy as np
import pandas as pd
import lightgbm as lgb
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

X = train[feat_cols]
X_test = test[feat_cols]

oof = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)

params = {
    "objective": "binary",
    "metric": "auc",
    "n_estimators": 8000,
    "learning_rate": 0.025,
    "num_leaves": 4,
    "linear_tree": True,
    "linear_lambda": 15.0,
    "max_bin": 511,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.45,
    "min_child_samples": 600,
    "cat_smooth": 50.0,
    "min_data_per_group": 200,
    "reg_alpha": 3.0,
    "reg_lambda": 40.0,
    "n_jobs": -1,
    "random_state": 2026,
    "verbose": -1,
}

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X.iloc[tr_idx], y[tr_idx],
        eval_set=[(X.iloc[va_idx], y[va_idx])],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(250, verbose=False)],
    )
    oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / 5.0
    fold_auc = roc_auc_score(y[va_idx], oof[va_idx])
    print(f"Fold {fold} | best_iter={model.best_iteration_:4d} | AUC={fold_auc:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)

save_predictions("lgb_linear_l4_v2", oof, test_preds, test["id"].values, y)
