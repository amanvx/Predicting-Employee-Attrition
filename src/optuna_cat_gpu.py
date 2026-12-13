import time
import optuna
import numpy as np
from catboost import CatBoostClassifier, Pool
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
    train[c] = train[c].astype(str)
train["uses_ai_tools_at_work"] = train["uses_ai_tools_at_work"].astype(np.int8)

X = train[feat_cols]
tr_pool = Pool(X.iloc[tr_idx], y[tr_idx], cat_features=cat_cols)
va_pool = Pool(X.iloc[va_idx], y[va_idx], cat_features=cat_cols)

def objective(trial):
    params = {
        "iterations": 8000,
        "learning_rate": 0.05,
        "depth": trial.suggest_int("depth", 2, 5),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 100.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
        "border_count": trial.suggest_categorical("border_count", [128, 254]),
        "eval_metric": "AUC",
        "task_type": "GPU",
        "random_seed": 42,
        "verbose": 0,
    }
    m = CatBoostClassifier(**params)
    m.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=250, verbose=0)
    p = m.predict_proba(va_pool)[:, 1]
    auc = roc_auc_score(y[va_idx], p)
    print(f"Trial {trial.number:2d} | AUC={auc:.6f} | iter={m.get_best_iteration():4d} | {trial.params}", flush=True)
    return auc

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=15)
print(f"\nBest CatBoost Fold0 AUC: {study.best_value:.6f} in {time.time()-t0:.1f}s")
print("Best params:", study.best_params)
