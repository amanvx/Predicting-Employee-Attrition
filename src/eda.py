import pandas as pd
import numpy as np

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
sub = pd.read_csv("data/sample_submission.csv")

print(f"Train shape: {train.shape}")
print(f"Test shape:  {test.shape}")
print(f"Sub shape:   {sub.shape}")
print("\nSample submission head:")
print(sub.head(3))

print("\nColumns and dtypes:")
for col in train.columns:
    n_tr = train[col].nunique(dropna=False)
    miss_tr = train[col].isna().mean()
    if col in test.columns:
        n_te = test[col].nunique(dropna=False)
        miss_te = test[col].isna().mean()
        print(f"  {col:30s} | {str(train[col].dtype):10s} | tr_uniq={n_tr:7d} miss={miss_tr:.4f} | te_uniq={n_te:7d} miss={miss_te:.4f}")
    else:
        print(f"  {col:30s} | {str(train[col].dtype):10s} | tr_uniq={n_tr:7d} miss={miss_tr:.4f} | [TARGET]")

target_col = [c for c in train.columns if c not in test.columns][0]
print(f"\nTarget column: {target_col}")
print(train[target_col].value_counts(dropna=False))
train[target_col] = (train[target_col] == 'Yes').astype(int)
print(f"Target positive rate: {train[target_col].mean():.6f}")

print("\nID ranges:")
print(f"  train id: {train['id'].min()} .. {train['id'].max()}")
print(f"  test  id: {test['id'].min()} .. {test['id'].max()}")

# Check duplicates (excluding id)
feat_cols = [c for c in test.columns if c != 'id']
print(f"\nDuplicate rows in train (excl id): {train.duplicated(subset=feat_cols).sum()}")
print(f"Duplicate rows in test (excl id):  {test.duplicated(subset=feat_cols).sum()}")

# Check exact overlap between train and test
merged = pd.merge(train[feat_cols + [target_col]], test[feat_cols].drop_duplicates(), on=feat_cols, how='inner')
print(f"Exact feature matches between train & test: {len(merged)}")

print("\nNumeric summary (train):")
num_cols = train[feat_cols].select_dtypes(include=[np.number]).columns.tolist()
print(train[num_cols].describe().T[['min', '25%', '50%', '75%', 'max', 'mean', 'std']])

print("\nCategorical summary (train):")
cat_cols = [c for c in feat_cols if c not in num_cols]
for c in cat_cols:
    vc = train[c].value_counts(dropna=False).head(10)
    print(f"\n  [{c}] (nunique={train[c].nunique()}):")
    for k, v in vc.items():
        te_cnt = (test[c] == k).sum()
        pos_rate = train.loc[train[c] == k, target_col].mean()
        print(f"    {str(k):30s}: tr={v:7d} ({v/len(train)*100:5.2f}%) | te={te_cnt:7d} | target_mean={pos_rate:.4f}")
