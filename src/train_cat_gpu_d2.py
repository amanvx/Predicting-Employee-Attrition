import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds, save_predictions

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)

feat_cols = [c for c in test.columns if c != "id"]
cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]
for c in cat_cols:
    train[c] = train[c].astype(str)
    test[c] = test[c].astype(str)
train["uses_ai_tools_at_work"] = train["uses_ai_tools_at_work"].astype(np.int8)
test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(np.int8)

X = train[feat_cols]
X_test = test[feat_cols]

oof = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)
test_pool = Pool(X_test, cat_features=cat_cols)

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    tr_pool = Pool(X.iloc[tr_idx], y[tr_idx], cat_features=cat_cols)
    va_pool = Pool(X.iloc[va_idx], y[va_idx], cat_features=cat_cols)

    model = CatBoostClassifier(
        iterations=10000,
        learning_rate=0.06,
        depth=2,
        l2_leaf_reg=82.5,
        random_strength=2.91,
        bagging_temperature=1.20,
        border_count=128,
        eval_metric="AUC",
        task_type="GPU",
        random_seed=777 + fold,
        verbose=2500,
    )
    model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=300, verbose=2500)
    oof[va_idx] = model.predict_proba(va_pool)[:, 1]
    test_preds += model.predict_proba(test_pool)[:, 1] / 5.0
    fold_auc = roc_auc_score(y[va_idx], oof[va_idx])
    print(f"Fold {fold} | best_iter={model.get_best_iteration():4d} | AUC={fold_auc:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)

save_predictions("cat_gpu_d2", oof, test_preds, test["id"].values, y)
