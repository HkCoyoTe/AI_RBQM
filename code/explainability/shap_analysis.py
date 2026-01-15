"""
SHAP Explainability for Site Risk Prediction (RBQM)
--------------------------------------------------
Purpose:
Explain Random Forest site risk predictions using SHAP
in a stable, reviewer-safe manner.
"""

import os
import shap
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.ensemble import RandomForestClassifier

PROCESSED_DIR = "data/processed"
PLOTS_DIR = "results/plots"

os.makedirs(PLOTS_DIR, exist_ok=True)


# -------------------------------------------------
# 1. Load Data
# -------------------------------------------------
X = pd.read_csv(f"{PROCESSED_DIR}/X_train.csv")
y = pd.read_csv(f"{PROCESSED_DIR}/y_train.csv").squeeze()


# -------------------------------------------------
# 2. Train Model (same as main model)
# -------------------------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42
)
model.fit(X, y)


# -------------------------------------------------
# 3. SHAP Explainability (ROBUST HANDLING)
# -------------------------------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# Handle multi-class / binary inconsistencies safely
if isinstance(shap_values, list):
    # Use SHAP values for positive (high-risk) class
    shap_matrix = shap_values[1]
else:
    shap_matrix = shap_values

# Ensure shape consistency
shap_matrix = np.array(shap_matrix)

# -------------------------------------------------
# 4. Plot SHAP Summary
# -------------------------------------------------
plt.figure()
shap.summary_plot(
    shap_matrix,
    X,
    feature_names=X.columns,
    show=False
)

plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/shap_feature_importance.png")
plt.close()

print("✔ SHAP feature importance plot saved")
