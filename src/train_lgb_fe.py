import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds, save_predictions
from features import build_features, add_oof_target_encoding

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)

print("Building engineered features...")
X_tr, X_te, cat_cols, num_cols = build_features(train, test)
print(f"Base engineered shape: X_tr={X_tr.shape}, X_te={X_te.shape} ({time.time()-t0:.1f}s)")

# Add OOF target encoding for categoricals & interactions
X_tr, X_te, te_cols = add_oof_target_encoding(X_tr, y, X_te, folds, cat_cols, smoothing=20.0)
print(f"After OOF TE shape: X_tr={X_tr.shape} ({time.time()-t0:.1f}s)")

# Map categoricals to int32 for LightGBM
for c in cat_cols:
    cats = sorted(X_tr[c].astype(str).unique())
    cat_map = {v: i for i, v in enumerate(cats)}
    X_tr[c] = X_tr[c].astype(str).map(cat_map).astype(np.int32)
    X_te[c] = X_te[c].astype(str).map(cat_map).fillna(-1).astype(np.int32)

oof = np.zeros(len(X_tr), dtype=np.float64)
test_preds = np.zeros(len(X_te), dtype=np.float64)

params = {
    "objective": "binary",
    "metric": "auc",
    "n_estimators": 4000,
    "learning_rate": 0.03,
    "num_leaves": 63,
    "max_depth": -1,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "min_child_samples": 60,
    "reg_alpha": 2.0,
    "reg_lambda": 10.0,
    "n_jobs": -1,
    "random_state": 42,
    "verbose": -1,
}

importances = np.zeros(X_tr.shape[1], dtype=np.float64)

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr.iloc[tr_idx], y[tr_idx],
        eval_set=[(X_tr.iloc[va_idx], y[va_idx])],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(150, verbose=False)],
    )
    oof[va_idx] = model.predict_proba(X_tr.iloc[va_idx])[:, 1]
    test_preds += model.predict_proba(X_te)[:, 1] / 5.0
    importances += model.feature_importances_ / 5.0
    fold_auc = roc_auc_score(y[va_idx], oof[va_idx])
    print(f"Fold {fold} | best_iter={model.best_iteration_:4d} | AUC={fold_auc:.6f} | elapsed={time.time()-t0:.1f}s")

save_predictions("fe_lgb_v1", oof, test_preds, test["id"].values, y)

imp_df = pd.DataFrame({"feature": X_tr.columns, "importance": importances}).sort_values("importance", ascending=False)
print("\nTop 25 features by importance:")
print(imp_df.head(25).to_string(index=False))
