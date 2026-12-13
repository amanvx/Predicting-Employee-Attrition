"""
Modal Cloud GPU Training Script for Kaggle Playground S6E12
Runs RealMLP (pytabkit) & TabM / Deep Tabular NN on A10G/A100 GPU using the exact same 5-fold CV split.

Setup (once):
  1. modal setup
  2. modal volume create s6e12-data
  3. modal volume put s6e12-data data/train.csv /train.csv
  4. modal volume put s6e12-data data/test.csv /test.csv
  5. modal volume put s6e12-data oof/folds_5skf.npy /folds_5skf.npy
Run:
  modal run modal_train.py
"""
import os
import modal

app = modal.App("kaggle-s6e12-attrition")
vol = modal.Volume.from_name("s6e12-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "pandas",
        "scikit-learn",
        "pytabkit",
        "catboost",
        "xgboost",
    )
)


@app.function(image=image, gpu="T4", volumes={"/data": vol}, timeout=3600)
def train_realmlp_5fold():
    import time
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from pytabkit import RealMLP_TD_Classifier

    t0 = time.time()
    train = pd.read_csv("/data/train.csv")
    test = pd.read_csv("/data/test.csv")
    folds = np.load("/data/folds_5skf.npy")

    y = (train["attrition"] == "Yes").astype(np.int64).values
    feat_cols = [c for c in test.columns if c != "id"]
    cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]

    for c in cat_cols:
        train[c] = train[c].astype(str)
        test[c] = test[c].astype(str)
    train["uses_ai_tools_at_work"] = train["uses_ai_tools_at_work"].astype(np.int8)
    test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(np.int8)

    X = train[feat_cols]
    X_test = test[feat_cols]

    oof = np.zeros(len(X), dtype=np.float64)
    test_preds = np.zeros(len(X_test), dtype=np.float64)

    for fold in range(5):
        tr_idx = folds != fold
        va_idx = folds == fold
        model = RealMLP_TD_Classifier(
            device="cuda",
            random_state=42 + fold,
            n_epochs=64,
            val_metric_name="1-auc_ovo",
        )
        model.fit(
            X.iloc[tr_idx], y[tr_idx],
            X_val=X.iloc[va_idx], y_val=y[va_idx],
            cat_col_names=cat_cols,
        )
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
        test_preds += model.predict_proba(X_test)[:, 1] / 5.0
        print(f"RealMLP Fold {fold} | AUC={roc_auc_score(y[va_idx], oof[va_idx]):.6f} | {time.time()-t0:.1f}s", flush=True)

    auc = roc_auc_score(y, oof)
    print(f"[RealMLP_TD] 5-Fold OOF AUC: {auc:.6f}", flush=True)
    return oof, test_preds


@app.local_entrypoint()
def main():
    import numpy as np
    oof, test_preds = train_realmlp_5fold.remote()
    os.makedirs("oof", exist_ok=True)
    np.save("oof/realmlp_modal_oof.npy", oof)
    np.save("oof/realmlp_modal_test.npy", test_preds)
    print("Saved oof/realmlp_modal_oof.npy and oof/realmlp_modal_test.npy!")
