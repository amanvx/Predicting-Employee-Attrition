import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds, save_predictions
from features import build_features

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)

print("Building engineered features for CatBoost...")
X_tr, X_te, cat_cols, num_cols = build_features(train, test)

for c in cat_cols:
    X_tr[c] = X_tr[c].astype(str)
    X_te[c] = X_te[c].astype(str)

oof = np.zeros(len(X_tr), dtype=np.float64)
test_preds = np.zeros(len(X_te), dtype=np.float64)

test_pool = Pool(X_te, cat_features=cat_cols)

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    tr_pool = Pool(X_tr.iloc[tr_idx], y[tr_idx], cat_features=cat_cols)
    va_pool = Pool(X_tr.iloc[va_idx], y[va_idx], cat_features=cat_cols)

    model = CatBoostClassifier(
        iterations=4000,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=10.0,
        eval_metric="AUC",
        random_seed=42 + fold,
        thread_count=-1,
        verbose=500,
    )
    model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=150, verbose=500)
    oof[va_idx] = model.predict_proba(va_pool)[:, 1]
    test_preds += model.predict_proba(test_pool)[:, 1] / 5.0
    fold_auc = roc_auc_score(y[va_idx], oof[va_idx])
    print(f"Fold {fold} | best_iter={model.get_best_iteration():4d} | AUC={fold_auc:.6f} | elapsed={time.time()-t0:.1f}s")

save_predictions("fe_cat_v1", oof, test_preds, test["id"].values, y)
