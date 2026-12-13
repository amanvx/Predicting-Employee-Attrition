import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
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

X = train[feat_cols].values.astype(np.float32)
X_test = test[feat_cols].values.astype(np.float32)
cat_mask = [c in cat_cols for c in feat_cols]

oof = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    model = HistGradientBoostingClassifier(
        max_iter=3000,
        learning_rate=0.05,
        max_leaf_nodes=5,
        min_samples_leaf=500,
        l2_regularization=30.0,
        max_features=0.5,
        categorical_features=cat_mask,
        early_stopping=True,
        validation_fraction=None,
        n_iter_no_change=100,
        scoring="roc_auc",
        random_state=42 + fold,
    )
    # Use explicit validation via warm_start or internal split; here sklearn HGB early_stopping uses 10% of tr_idx
    model.set_params(validation_fraction=0.1)
    model.fit(X[tr_idx], y[tr_idx])
    oof[va_idx] = model.predict_proba(X[va_idx])[:, 1]
    test_preds += model.predict_proba(X_test)[:, 1] / 5.0
    fold_auc = roc_auc_score(y[va_idx], oof[va_idx])
    print(f"Fold {fold} | n_iter={model.n_iter_:4d} | AUC={fold_auc:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)

save_predictions("hgb_l5", oof, test_preds, test["id"].values, y)
