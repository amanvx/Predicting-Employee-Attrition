import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from utils import load_raw, get_folds, save_predictions

torch.set_num_threads(12)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_num, n_bins=16, sigma=0.1):
        super().__init__()
        self.coeffs = nn.Parameter(torch.randn(n_num, n_bins) * sigma)

    def forward(self, x):
        # x: (B, n_num)
        v = 2.0 * math.pi * x.unsqueeze(-1) * self.coeffs.unsqueeze(0)
        return torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(1)


class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class TabResNet(nn.Module):
    def __init__(self, n_num, cat_cardinalities, d_model=192, n_blocks=3, n_bins=16, dropout=0.15):
        super().__init__()
        self.num_emb = PeriodicEmbeddings(n_num, n_bins=n_bins, sigma=0.1)
        num_emb_dim = n_num * n_bins * 2

        self.cat_embs = nn.ModuleList([
            nn.Embedding(card, min(16, (card + 1) // 2 + 2))
            for card in cat_cardinalities
        ])
        cat_dim = sum(e.embedding_dim for e in self.cat_embs)

        in_dim = num_emb_dim + n_num + cat_dim
        self.in_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([ResBlock(d_model, dropout=dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_num, x_cat):
        embs = [self.num_emb(x_num), x_num]
        for i, emb_layer in enumerate(self.cat_embs):
            embs.append(emb_layer(x_cat[:, i]))
        h = self.in_proj(torch.cat(embs, dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


def main():
    t0 = time.time()
    train, test, y = load_raw()
    folds = get_folds(y)

    feat_cols = [c for c in test.columns if c != "id"]
    cat_cols = [c for c in feat_cols if train[c].dtype == "object" or str(train[c].dtype) == "str"]
    num_cols = [c for c in feat_cols if c not in cat_cols and c != "uses_ai_tools_at_work"]

    # Add top domain composites to help NN even further
    for df in (train, test):
        df["uses_ai_tools_at_work"] = df["uses_ai_tools_at_work"].astype(np.float32)
        df["burnout_minus_engagement"] = (df["burnout_score"] - df["engagement_score"]).astype(np.float32)
        df["wellbeing_sum"] = (
            df["engagement_score"] + df["manager_support_score"]
            + df["work_life_balance_score"] - df["burnout_score"]
        ).astype(np.float32)
        wm_num = df["work_mode"].astype(str).map({"Remote": 0.0, "Hybrid": 1.0, "Onsite": 2.0}).astype(np.float32)
        df["effective_commute"] = (df["commute_minutes"] * wm_num).astype(np.float32)

    num_cols = num_cols + ["uses_ai_tools_at_work", "burnout_minus_engagement", "wellbeing_sum", "effective_commute"]

    cat_cardinalities = []
    X_tr_cat = np.zeros((len(train), len(cat_cols)), dtype=np.int64)
    X_te_cat = np.zeros((len(test), len(cat_cols)), dtype=np.int64)
    for i, c in enumerate(cat_cols):
        cats = sorted(train[c].astype(str).unique())
        cmap = {v: idx for idx, v in enumerate(cats)}
        X_tr_cat[:, i] = train[c].astype(str).map(cmap).fillna(0).astype(np.int64).values
        X_te_cat[:, i] = test[c].astype(str).map(cmap).fillna(0).astype(np.int64).values
        cat_cardinalities.append(len(cats))

    X_tr_num_raw = train[num_cols].values.astype(np.float32)
    X_te_num_raw = test[num_cols].values.astype(np.float32)

    oof = np.zeros(len(train), dtype=np.float64)
    test_preds = np.zeros(len(test), dtype=np.float64)

    batch_size = 2048
    epochs = 14

    for fold in range(5):
        torch.manual_seed(42 + fold)
        np.random.seed(42 + fold)

        tr_idx = folds != fold
        va_idx = folds == fold

        scaler = StandardScaler()
        X_tr_n = scaler.fit_transform(X_tr_num_raw[tr_idx]).astype(np.float32)
        X_va_n = scaler.transform(X_tr_num_raw[va_idx]).astype(np.float32)
        X_te_n = scaler.transform(X_te_num_raw).astype(np.float32)

        tr_ds = TensorDataset(
            torch.from_numpy(X_tr_n),
            torch.from_numpy(X_tr_cat[tr_idx]),
            torch.from_numpy(y[tr_idx].astype(np.float32)),
        )
        va_ds = TensorDataset(
            torch.from_numpy(X_va_n),
            torch.from_numpy(X_tr_cat[va_idx]),
        )
        te_ds = TensorDataset(
            torch.from_numpy(X_te_n),
            torch.from_numpy(X_te_cat),
        )

        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
        va_loader = DataLoader(va_ds, batch_size=4096, shuffle=False)
        te_loader = DataLoader(te_ds, batch_size=4096, shuffle=False)

        model = TabResNet(len(num_cols), cat_cardinalities, d_model=192, n_blocks=3, n_bins=16, dropout=0.15).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        loss_fn = nn.BCEWithLogitsLoss()

        best_auc = 0.0
        best_va_preds = None
        best_state = None

        for ep in range(epochs):
            model.train()
            for bx_n, bx_c, by in tr_loader:
                bx_n, bx_c, by = bx_n.to(DEVICE), bx_c.to(DEVICE), by.to(DEVICE)
                opt.zero_grad()
                logits = model(bx_n, bx_c)
                loss = loss_fn(logits, by)
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            va_preds = []
            with torch.no_grad():
                for bx_n, bx_c in va_loader:
                    bx_n, bx_c = bx_n.to(DEVICE), bx_c.to(DEVICE)
                    va_preds.append(torch.sigmoid(model(bx_n, bx_c)).cpu().numpy())
            va_preds = np.concatenate(va_preds)
            auc = roc_auc_score(y[va_idx], va_preds)
            if auc > best_auc:
                best_auc = auc
                best_va_preds = va_preds
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        oof[va_idx] = best_va_preds
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        model.eval()
        te_fold_preds = []
        with torch.no_grad():
            for bx_n, bx_c in te_loader:
                bx_n, bx_c = bx_n.to(DEVICE), bx_c.to(DEVICE)
                te_fold_preds.append(torch.sigmoid(model(bx_n, bx_c)).cpu().numpy())
        test_preds += np.concatenate(te_fold_preds) / 5.0
        print(f"Fold {fold} | best_AUC={best_auc:.6f} | elapsed={time.time()-t0:.1f}s", flush=True)

    save_predictions("tabresnet_v1", oof, test_preds, test["id"].values, y)


if __name__ == "__main__":
    main()
