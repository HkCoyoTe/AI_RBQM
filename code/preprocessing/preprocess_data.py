"""
Preprocessing & Feature Engineering for AI-Powered RBQM
-------------------------------------------------------
Purpose:
- Clean and normalize synthetic clinical trial datasets
- Engineer model-ready features
- Handle class imbalance using SMOTE
- Generate reproducible train/test splits

This module supports:
- Site risk prediction (Random Forest)
- Anomaly detection (Isolation Forest)
- Downstream explainability (SHAP)
"""

import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

RANDOM_SEED = 42

RAW_DATA_DIR = "data"
PROCESSED_DIR = "data/processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)


# -------------------------------------------------
# 1. Load Raw Datasets
# -------------------------------------------------
def load_data():
    site_df = pd.read_csv(f"{RAW_DATA_DIR}/site_level_data.csv")
    enrollment_df = pd.read_csv(f"{RAW_DATA_DIR}/enrollment_time_series.csv")
    query_df = pd.read_csv(f"{RAW_DATA_DIR}/query_data.csv")

    return site_df, enrollment_df, query_df


# -------------------------------------------------
# 2. Site-Level Feature Engineering
# -------------------------------------------------
def preprocess_site_data(site_df):
    features = site_df.drop(columns=["site_id", "high_risk_label"])
    labels = site_df["high_risk_label"]

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    X = pd.DataFrame(features_scaled, columns=features.columns)
    y = labels

    X.to_csv(f"{PROCESSED_DIR}/site_features.csv", index=False)
    y.to_csv(f"{PROCESSED_DIR}/site_labels.csv", index=False)

    return X, y


# -------------------------------------------------
# 3. Enrollment Time-Series Aggregation
# -------------------------------------------------
def preprocess_enrollment_data(enrollment_df):
    agg_df = enrollment_df.groupby("site_id").agg(
        total_enrollment=("patients_enrolled", "sum"),
        avg_monthly_enrollment=("patients_enrolled", "mean"),
        enrollment_std=("patients_enrolled", "std")
    ).reset_index()

    agg_df.fillna(0, inplace=True)

    agg_df.to_csv(f"{PROCESSED_DIR}/enrollment_features.csv", index=False)
    return agg_df


# -------------------------------------------------
# 4. Query-Level Feature Engineering
# -------------------------------------------------
def preprocess_query_data(query_df):
    agg_df = query_df.groupby("site_id").agg(
        total_queries=("query_text", "count"),
        avg_resolution_days=("resolution_days", "mean"),
        high_severity_ratio=("severity_encoded", lambda x: np.mean(x == 2))
    ).reset_index()

    agg_df.to_csv(f"{PROCESSED_DIR}/query_features.csv", index=False)
    return agg_df


# -------------------------------------------------
# 5. Merge All Features for Site Risk Model
# -------------------------------------------------
def merge_features(site_X, enrollment_df, query_df):
    merged = site_X.copy()
    merged["site_id"] = range(1, len(site_X) + 1)

    merged = merged.merge(enrollment_df, on="site_id", how="left")
    merged = merged.merge(query_df, on="site_id", how="left")

    merged.fillna(0, inplace=True)
    merged.drop(columns=["site_id"], inplace=True)

    return merged


# -------------------------------------------------
# 6. Train-Test Split + SMOTE
# -------------------------------------------------
def split_and_balance(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=y
    )

    smote = SMOTE(random_state=RANDOM_SEED)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    X_train_bal.to_csv(f"{PROCESSED_DIR}/X_train.csv", index=False)
    X_test.to_csv(f"{PROCESSED_DIR}/X_test.csv", index=False)
    y_train_bal.to_csv(f"{PROCESSED_DIR}/y_train.csv", index=False)
    y_test.to_csv(f"{PROCESSED_DIR}/y_test.csv", index=False)

    return X_train_bal, X_test, y_train_bal, y_test


# -------------------------------------------------
# Main Execution
# -------------------------------------------------
if __name__ == "__main__":
    print("Starting preprocessing pipeline...\n")

    site_df, enrollment_df, query_df = load_data()

    site_X, site_y = preprocess_site_data(site_df)
    enrollment_features = preprocess_enrollment_data(enrollment_df)
    query_features = preprocess_query_data(query_df)

    full_X = merge_features(site_X, enrollment_features, query_features)

    split_and_balance(full_X, site_y)

    print("✔ Preprocessing complete. Processed data saved.")
