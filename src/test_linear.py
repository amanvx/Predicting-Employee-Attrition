import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds, save_predictions

t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)

feat_cols = [c for c in test.columns if c != "id"]
cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]
num_cols = [c for c in feat_cols if c not in cat_cols]

for c in cat_cols:
    train[c] = train[c].astype(str)
    test[c] = test[c].astype(str)
train["uses_ai_tools_at_work"] = train["uses_ai_tools_at_work"].astype(float)
test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(float)

oof = np.zeros(len(train), dtype=np.float64)
test_preds = np.zeros(len(test), dtype=np.float64)

for fold in range(5):
    tr_idx = folds != fold
    va_idx = folds == fold
    pre = ColumnTransformer([
        ("num", Pipeline([("sc", StandardScaler()), ("sp", SplineTransformer(n_knots=6, degree=3))]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    clf = Pipeline([
        ("pre", pre),
        ("lr", LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")),
    ])
    clf.fit(train.loc[tr_idx, feat_cols], y[tr_idx])
    oof[va_idx] = clf.predict_proba(train.loc[va_idx, feat_cols])[:, 1]
    test_preds += clf.predict_proba(test[feat_cols])[:, 1] / 5.0
    print(f"Fold {fold} | AUC={roc_auc_score(y[va_idx], oof[va_idx]):.6f} | elapsed={time.time()-t0:.1f}s")

save_predictions("baseline_spline_lr", oof, test_preds, test["id"].values, y)
