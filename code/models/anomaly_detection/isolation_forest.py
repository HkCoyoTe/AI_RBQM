"""
Isolation Forest for RBQM Anomaly Detection
------------------------------------------
Purpose:
Detect anomalous clinical trial sites based on operational behavior.

Inputs:
- data/processed/site_features.csv
- data/processed/enrollment_features.csv
- data/processed/query_features.csv

Outputs:
- results/metrics/anomaly_metrics.json
- results/plots/anomaly_scores.png
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42

PROCESSED_DIR = "data/processed"
METRICS_DIR = "results/metrics"
PLOTS_DIR = "results/plots"

os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


# -------------------------------------------------
# 1. Load Features
# -------------------------------------------------
def load_features():
    site = pd.read_csv(f"{PROCESSED_DIR}/site_features.csv")
    enrollment = pd.read_csv(f"{PROCESSED_DIR}/enrollment_features.csv")
    query = pd.read_csv(f"{PROCESSED_DIR}/query_features.csv")

    X = pd.concat([site, enrollment.drop(columns=["site_id"]),
                   query.drop(columns=["site_id"])], axis=1)

    return X


# -------------------------------------------------
# 2. Train Isolation Forest
# -------------------------------------------------
def train_model(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.15,
        random_state=RANDOM_SEED
    )

    model.fit(X_scaled)
    scores = model.decision_function(X_scaled)
    anomalies = model.predict(X_scaled)

    return scores, anomalies


# -------------------------------------------------
# 3. Save Metrics
# -------------------------------------------------
def save_metrics(scores, anomalies):
    metrics = {
        "total_sites": len(scores),
        "anomalous_sites": int((anomalies == -1).sum()),
        "anomaly_ratio": float((anomalies == -1).mean())
    }

    with open(f"{METRICS_DIR}/anomaly_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("✔ Anomaly metrics saved")


# -------------------------------------------------
# 4. Plot Anomaly Scores
# -------------------------------------------------
def plot_scores(scores):
    plt.figure()
    plt.hist(scores, bins=20)
    plt.title("Isolation Forest Anomaly Scores")
    plt.xlabel("Anomaly Score")
    plt.ylabel("Number of Sites")

    plt.savefig(f"{PLOTS_DIR}/anomaly_scores.png")
    plt.close()

    print("✔ Anomaly score plot saved")


# -------------------------------------------------
# Main Execution
# -------------------------------------------------
if __name__ == "__main__":
    print("Running Isolation Forest anomaly detection...\n")

    X = load_features()
    scores, anomalies = train_model(X)

    save_metrics(scores, anomalies)
    plot_scores(scores)

    print("\n✔ Anomaly detection complete.")