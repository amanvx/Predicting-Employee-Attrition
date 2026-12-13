import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA_DIR = "data"
OOF_DIR = "oof"
SUB_DIR = "submissions"
FOLDS_PATH = os.path.join(OOF_DIR, "folds_5skf.npy")
N_SPLITS = 5
SEED = 42


def ensure_dirs():
    os.makedirs(OOF_DIR, exist_ok=True)
    os.makedirs(SUB_DIR, exist_ok=True)


def load_raw():
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    y = (train["attrition"] == "Yes").astype(np.int8).values
    train = train.drop(columns=["attrition"])
    return train, test, y


def get_folds(y, n_splits=N_SPLITS, seed=SEED):
    ensure_dirs()
    if os.path.exists(FOLDS_PATH):
        folds = np.load(FOLDS_PATH)
        if len(folds) == len(y):
            return folds
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(y), dtype=np.int8)
    for fold, (_, va_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        folds[va_idx] = fold
    np.save(FOLDS_PATH, folds)
    return folds


def save_predictions(name, oof_preds, test_preds, test_ids, y_true):
    ensure_dirs()
    auc = roc_auc_score(y_true, oof_preds)
    np.save(os.path.join(OOF_DIR, f"{name}_oof.npy"), oof_preds.astype(np.float64))
    np.save(os.path.join(OOF_DIR, f"{name}_test.npy"), test_preds.astype(np.float64))
    sub_path = os.path.join(SUB_DIR, f"{name}.csv")
    sub = pd.DataFrame({"id": test_ids, "attrition": np.clip(test_preds, 0.0, 1.0)})
    sub.to_csv(sub_path, index=False)
    print(f"[{name}] OOF ROC AUC: {auc:.6f} | saved {sub_path}")
    return auc
