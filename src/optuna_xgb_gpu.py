import time
import optuna
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds

optuna.logging.set_verbosity(optuna.logging.WARNING)
t0 = time.time()
train, test, y = load_raw()
folds = get_folds(y)
tr_idx = folds != 0
va_idx = folds == 0

feat_cols = [c for c in test.columns if c != "id"]
cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]
for c in cat_cols:
    cats = sorted(train[c].astype(str).unique())
    train[c] = train[c].astype(str).map({v: i for i, v in enumerate(cats)}).astype(np.int32)
train["uses_ai_tools_at_work"] = train["uses_ai_tools_at_work"].astype(np.int8)

feature_types = ["c" if c in cat_cols else "q" for c in feat_cols]
X = train[feat_cols].values.astype(np.float32)

def objective(trial):
    params = {
        "n_estimators": 8000,
        "learning_rate": 0.04,
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "min_child_weight": trial.suggest_int("min_child_weight", 50, 2000, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.25, 0.85),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.5, 30.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 5.0, 200.0, log=True),
        "max_bin": trial.suggest_categorical("max_bin", [256, 512, 1024]),
        "eval_metric": "auc",
        "tree_method": "hist",
        "device": "cuda",
        "enable_categorical": True,
        "feature_types": feature_types,
        "early_stopping_rounds": 200,
        "random_state": 42,
    }
    m = xgb.XGBClassifier(**params)
    m.fit(X[tr_idx], y[tr_idx], eval_set=[(X[va_idx], y[va_idx])], verbose=False)
    p = m.predict_proba(X[va_idx])[:, 1]
    auc = roc_auc_score(y[va_idx], p)
    print(f"Trial {trial.number:2d} | AUC={auc:.6f} | iter={m.best_iteration:4d} | {trial.params}", flush=True)
    return auc

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=25)
print(f"\nBest Fold0 AUC: {study.best_value:.6f} in {time.time()-t0:.1f}s")
print("Best params:", study.best_params)
