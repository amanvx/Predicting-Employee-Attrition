import numpy as np
import pandas as pd

CAT_COLS = [
    "gender", "marital_status", "education_level", "department",
    "job_role", "work_mode", "uses_ai_tools_at_work"
]

INTERACTION_CAT_COLS = [
    "wm_role", "wm_dept", "wm_level", "wm_marital",
    "role_level", "dept_level", "perf_stock", "wm_ai"
]


def build_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Build deterministic domain, interaction, and group-aggregation features
    without any target leakage. Returns (X_train_df, X_test_df, cat_cols, num_cols).
    """
    n_tr = len(train_df)
    df = pd.concat([train_df, test_df], ignore_index=True)

    # Ensure clean string types for categoricals
    for c in ["gender", "marital_status", "education_level", "department", "job_role", "work_mode"]:
        df[c] = df[c].astype(str)
    df["uses_ai_tools_at_work"] = df["uses_ai_tools_at_work"].astype(int)

    # 1. Psychological & Wellbeing Composites
    df["burnout_minus_engagement"] = df["burnout_score"] - df["engagement_score"]
    df["burnout_div_engagement"] = df["burnout_score"] / (df["engagement_score"] + 0.1)
    df["wellbeing_sum"] = (
        df["engagement_score"] + df["manager_support_score"]
        + df["work_life_balance_score"] - df["burnout_score"]
    )
    df["support_x_engagement"] = df["manager_support_score"] * df["engagement_score"]
    df["burnout_x_overtime"] = df["burnout_score"] * df["overtime_hours_per_week"]
    df["burnout_minus_wlb"] = df["burnout_score"] - df["work_life_balance_score"]
    df["burnout_minus_support"] = df["burnout_score"] - df["manager_support_score"]
    df["wlb_plus_support"] = df["work_life_balance_score"] + df["manager_support_score"]
    df["ai_risk_x_no_ai"] = df["perceived_ai_job_risk"] * (1.0 - df["uses_ai_tools_at_work"])
    df["ai_risk_minus_support"] = df["perceived_ai_job_risk"] - df["manager_support_score"]
    df["ai_risk_x_burnout"] = df["perceived_ai_job_risk"] * df["burnout_score"]

    # 2. Compensation, Career & Tenure
    df["income_per_level"] = df["monthly_income"] / df["job_level"]
    df["log_income"] = np.log1p(df["monthly_income"])
    df["income_per_total_year"] = df["monthly_income"] / (df["total_working_years"] + 1.0)
    df["income_per_company_year"] = df["monthly_income"] / (df["years_at_company"] + 1.0)
    df["income_per_age"] = df["monthly_income"] / df["age"]
    df["hike_per_perf"] = df["salary_hike_pct"] / df["performance_rating"]
    df["hike_x_perf"] = df["salary_hike_pct"] * df["performance_rating"]
    df["review_x_perf"] = df["last_review_score"] * df["performance_rating"]
    df["promo_stagnation"] = df["years_since_promotion"] / (df["years_at_company"] + 0.5)
    df["tenure_ratio"] = df["years_at_company"] / (df["total_working_years"] + 0.5)
    df["prior_years"] = np.maximum(0.0, df["total_working_years"] - df["years_at_company"])
    df["avg_tenure_per_company"] = df["total_working_years"] / (df["num_prior_companies"] + 1.0)
    df["career_start_age"] = df["age"] - df["total_working_years"]
    df["company_join_age"] = df["age"] - df["years_at_company"]
    df["promo_x_burnout"] = df["years_since_promotion"] * df["burnout_score"]

    # 3. Work-Life, Commute & Travel
    wm_map = {"Remote": 0.0, "Hybrid": 1.0, "Onsite": 2.0}
    df["work_mode_num"] = df["work_mode"].map(wm_map).astype(np.float32)
    df["effective_commute"] = df["commute_minutes"] * df["work_mode_num"]
    df["overtime_x_commute"] = df["overtime_hours_per_week"] * df["commute_minutes"]
    df["overtime_x_eff_commute"] = df["overtime_hours_per_week"] * df["effective_commute"]
    df["travel_per_week"] = df["business_travel_days_per_year"] / 52.0
    df["total_extra_hours"] = df["overtime_hours_per_week"] + (df["effective_commute"] * 2.5 / 60.0)
    df["training_per_tenure"] = df["training_hours"] / (df["years_at_company"] + 1.0)

    # 4. Interaction Categoricals
    df["wm_role"] = df["work_mode"] + "_" + df["job_role"]
    df["wm_dept"] = df["work_mode"] + "_" + df["department"]
    df["wm_level"] = df["work_mode"] + "_" + df["job_level"].astype(str)
    df["wm_marital"] = df["work_mode"] + "_" + df["marital_status"]
    df["role_level"] = df["job_role"] + "_" + df["job_level"].astype(str)
    df["dept_level"] = df["department"] + "_" + df["job_level"].astype(str)
    df["perf_stock"] = df["performance_rating"].astype(str) + "_" + df["stock_option_level"].astype(str)
    df["wm_ai"] = df["work_mode"] + "_" + df["uses_ai_tools_at_work"].astype(str)

    # 5. Group Aggregations (feature-only, zero target leakage)
    group_specs = [
        ("role_level", "monthly_income"),
        ("dept_level", "monthly_income"),
        ("job_role", "monthly_income"),
        ("wm_role", "burnout_score"),
        ("wm_role", "engagement_score"),
        ("performance_rating", "salary_hike_pct"),
        ("job_role", "overtime_hours_per_week"),
        ("work_mode", "work_life_balance_score"),
    ]
    for grp, col in group_specs:
        grp_mean = df.groupby(grp)[col].transform("mean")
        grp_std = df.groupby(grp)[col].transform("std").fillna(1.0)
        df[f"{col}_diff_{grp}"] = (df[col] - grp_mean).astype(np.float32)
        df[f"{col}_z_{grp}"] = ((df[col] - grp_mean) / (grp_std + 1e-5)).astype(np.float32)

    # 6. Frequency Encoding
    for col in ["job_role", "department", "role_level", "wm_role"]:
        freq = df[col].value_counts(normalize=True)
        df[f"{col}_freq"] = df[col].map(freq).astype(np.float32)

    all_cat_cols = [
        "gender", "marital_status", "education_level", "department",
        "job_role", "work_mode",
        "wm_role", "wm_dept", "wm_level", "wm_marital",
        "role_level", "dept_level", "perf_stock", "wm_ai"
    ]

    feat_cols = [c for c in df.columns if c != "id"]
    num_cols = [c for c in feat_cols if c not in all_cat_cols]

    # Downcast float64 to float32 for speed and memory
    for c in num_cols:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)

    X_tr = df.iloc[:n_tr][feat_cols].reset_index(drop=True)
    X_te = df.iloc[n_tr:][feat_cols].reset_index(drop=True)
    return X_tr, X_te, all_cat_cols, num_cols


def add_oof_target_encoding(X_tr, y_tr, X_te, folds, te_cols, smoothing=20.0):
    """
    Leak-free out-of-fold smoothed target encoding for categorical columns.
    Returns (X_tr_with_te, X_te_with_te, new_te_col_names).
    """
    X_tr = X_tr.copy()
    X_te = X_te.copy()
    global_mean = float(np.mean(y_tr))
    te_names = []

    for col in te_cols:
        te_col = f"{col}_te"
        te_names.append(te_col)
        oof_te = np.zeros(len(X_tr), dtype=np.float32)
        te_acc = np.zeros(len(X_te), dtype=np.float32)

        tr_series = X_tr[col].astype(str)
        te_series = X_te[col].astype(str)

        for fold in np.unique(folds):
            tr_mask = folds != fold
            va_mask = folds == fold

            stats = pd.DataFrame({"k": tr_series[tr_mask], "y": y_tr[tr_mask]}).groupby("k")["y"].agg(["count", "mean"])
            smooth = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)

            oof_te[va_mask] = tr_series[va_mask].map(smooth).fillna(global_mean).values
            te_acc += te_series.map(smooth).fillna(global_mean).values / len(np.unique(folds))

        X_tr[te_col] = oof_te
        X_te[te_col] = te_acc

    return X_tr, X_te, te_names
