import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

train = pd.read_csv("data/train.csv")
y = (train["attrition"] == "Yes").astype(int)

# 1. Check job_role x work_mode and department x work_mode
print("=== work_mode x uses_ai_tools_at_work ===")
print(train.assign(y=y).groupby(["work_mode", "uses_ai_tools_at_work"])["y"].agg(["count", "mean"]))

# 2. Check composite score correlations
scores = [
    "engagement_score", "burnout_score", "manager_support_score",
    "work_life_balance_score", "overtime_hours_per_week",
    "performance_rating", "salary_hike_pct", "years_since_promotion",
    "perceived_ai_job_risk", "commute_minutes", "last_review_score"
]
print("\n=== Correlation matrix among top numeric predictors ===")
corr = train[scores].corr()
print(corr.round(3).to_string())

# 3. Check simple linear/non-linear combinations
combos = {
    "burnout_minus_engagement": train["burnout_score"] - train["engagement_score"],
    "burnout_div_engagement": train["burnout_score"] / (train["engagement_score"] + 0.1),
    "wellbeing_sum": train["engagement_score"] + train["manager_support_score"] + train["work_life_balance_score"] - train["burnout_score"],
    "income_per_level": train["monthly_income"] / train["job_level"],
    "income_per_age": train["monthly_income"] / train["age"],
    "tenure_ratio": train["years_at_company"] / (train["total_working_years"] + 0.5),
    "promo_stagnation": train["years_since_promotion"] / (train["years_at_company"] + 0.5),
    "overtime_x_commute": train["overtime_hours_per_week"] * train["commute_minutes"],
    "hike_per_perf": train["salary_hike_pct"] / train["performance_rating"],
}
print("\n=== Univariate AUC of candidate engineered ratios ===")
for name, s in combos.items():
    auc = roc_auc_score(y, s)
    print(f"  {name:30s} | |AUC|={max(auc, 1-auc):.5f} (raw={auc:.5f})")
