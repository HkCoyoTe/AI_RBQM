"""
Random Forest for Site Risk Prediction (RBQM)
---------------------------------------------
Purpose:
Predict high-risk clinical trial sites using engineered features.

Inputs:
- data/processed/X_train.csv
- data/processed/X_test.csv
- data/processed/y_train.csv
- data/processed/y_test.csv

Outputs:
- results/metrics/site_risk_metrics.json
- results/plots/roc_site_risk.png
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
    roc_curve
)

RANDOM_SEED = 42

PROCESSED_DIR = "data/processed"
METRICS_DIR = "results/metrics"
PLOTS_DIR = "results/plots"

os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


# -------------------------------------------------
# 1. Load Data
# -------------------------------------------------
def load_data():
    X_train = pd.read_csv(f"{PROCESSED_DIR}/X_train.csv")
    X_test = pd.read_csv(f"{PROCESSED_DIR}/X_test.csv")
    y_train = pd.read_csv(f"{PROCESSED_DIR}/y_train.csv").squeeze()
    y_test = pd.read_csv(f"{PROCESSED_DIR}/y_test.csv").squeeze()

    return X_train, X_test, y_train, y_test


# -------------------------------------------------
# 2. Train Random Forest
# -------------------------------------------------
def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        random_state=RANDOM_SEED,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)
    return model


# -------------------------------------------------
# 3. Evaluate Model
# -------------------------------------------------
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "f1_score": f1_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred)
    }

    return metrics, y_prob


# -------------------------------------------------
# 4. Save Metrics
# -------------------------------------------------
def save_metrics(metrics):
    with open(f"{METRICS_DIR}/site_risk_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("✔ Site risk metrics saved")


# -------------------------------------------------
# 5. Plot ROC Curve
# -------------------------------------------------
def plot_roc(y_test, y_prob):
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    plt.figure()
    plt.plot(fpr, tpr, label="Random Forest")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve – Site Risk Prediction")
    plt.legend()

    plt.savefig(f"{PLOTS_DIR}/roc_site_risk.png")
    plt.close()

    print("✔ ROC curve saved")


# -------------------------------------------------
# Main Execution
# -------------------------------------------------
if __name__ == "__main__":
    print("Training Random Forest site risk model...\n")

    X_train, X_test, y_train, y_test = load_data()

    model = train_model(X_train, y_train)
    metrics, y_prob = evaluate_model(model, X_test, y_test)

    save_metrics(metrics)
    plot_roc(y_test, y_prob)

    print("\n✔ Site risk prediction complete.")