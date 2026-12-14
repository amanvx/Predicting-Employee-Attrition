import numpy as np
import pandas as pd

train = pd.read_csv("data/train.csv")
y = (train["attrition"] == "Yes").astype(int)
train["y"] = y

# 1. Check 1-decimal floats at .9 -> .0 transitions across all integer boundaries
float_cols = [
    "salary_hike_pct", "years_at_company", "total_working_years",
    "years_since_promotion", "overtime_hours_per_week",
    "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "last_review_score", "perceived_ai_job_risk"
]

print("=== Max integer-boundary jump |mean(k.0) - mean((k-1).9)| (min_count=200) ===")
for c in float_cols:
    g = train.groupby(c)["y"].agg(["count", "mean"])
    jumps = []
    for k in range(1, 25):
        v0 = round(k - 0.1, 1)
        v1 = float(k)
        if v0 in g.index and v1 in g.index:
            if g.loc[v0, "count"] >= 200 and g.loc[v1, "count"] >= 200:
                jumps.append((k, g.loc[v1, "mean"] - g.loc[v0, "mean"]))
    if jumps:
        max_j = max(jumps, key=lambda x: abs(x[1]))
        avg_abs = np.mean([abs(j[1]) for j in jumps])
        print(f"  {c:28s}: n_jumps={len(jumps):2d} | avg|jump|={avg_abs:.4f} | max_jump={max_j[1]:+.4f} at {max_j[0]}")

# 2. Check integer features for threshold jumps (age, commute_minutes, training_hours, business_travel_days_per_year)
print("\n=== Integer features: max adjacent step jump |mean(k) - mean(k-1)| (min_count=500) ===")
for c in ["age", "commute_minutes", "training_hours", "business_travel_days_per_year"]:
    g = train.groupby(c)["y"].agg(["count", "mean"])
    jumps = []
    for k in g.index:
        if (k - 1) in g.index and g.loc[k, "count"] >= 500 and g.loc[k - 1, "count"] >= 500:
            jumps.append((k, g.loc[k, "mean"] - g.loc[k - 1, "mean"]))
    if jumps:
        jumps.sort(key=lambda x: -abs(x[1]))
        top3 = ", ".join([f"{k}:{j:+.4f}" for k, j in jumps[:4]])
        print(f"  {c:30s}: {top3}")
