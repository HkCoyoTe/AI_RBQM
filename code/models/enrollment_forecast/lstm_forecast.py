"""
LSTM Enrollment Forecasting for RBQM
-----------------------------------
Purpose:
Forecast future enrollment trends at clinical trial sites
to identify underperforming sites early.

Inputs:
- data/enrollment_time_series.csv

Outputs:
- results/metrics/enrollment_metrics.json
- results/plots/enrollment_forecast.png
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn

DATA_DIR = "data"
METRICS_DIR = "results/metrics"
PLOTS_DIR = "results/plots"

os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

SEQUENCE_LENGTH = 3
EPOCHS = 50
LEARNING_RATE = 0.01


# -------------------------------------------------
# 1. Load Enrollment Data
# -------------------------------------------------
def load_data():
    df = pd.read_csv(f"{DATA_DIR}/enrollment_time_series.csv")
    return df


# -------------------------------------------------
# 2. Prepare Time Series Sequences
# -------------------------------------------------
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


# -------------------------------------------------
# 3. LSTM Model Definition
# -------------------------------------------------
class EnrollmentLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)


# -------------------------------------------------
# 4. Train & Evaluate Model
# -------------------------------------------------
def train_and_evaluate(series):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.reshape(-1, 1))

    X, y = create_sequences(scaled, SEQUENCE_LENGTH)

    X_train = torch.tensor(X, dtype=torch.float32)
    y_train = torch.tensor(y, dtype=torch.float32)

    model = EnrollmentLSTM()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        output = model(X_train)
        loss = criterion(output, y_train)
        loss.backward()
        optimizer.step()

    predictions = model(X_train).detach().numpy()
    predictions = scaler.inverse_transform(predictions)
    actual = scaler.inverse_transform(y_train.numpy())

    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))

    return actual, predictions, mae, rmse


# -------------------------------------------------
# Main Execution
# -------------------------------------------------
if __name__ == "__main__":
    print("Running LSTM enrollment forecasting...\n")

    df = load_data()

    # Aggregate enrollment across all sites (RBQM-level signal)
    enrollment_series = df.groupby("month")["patients_enrolled"].sum().values

    actual, predicted, mae, rmse = train_and_evaluate(enrollment_series)

    # Save metrics
    metrics = {
        "MAE": mae,
        "RMSE": rmse
    }

    with open(f"{METRICS_DIR}/enrollment_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # Plot forecast
    plt.figure()
    plt.plot(actual, label="Actual Enrollment")
    plt.plot(predicted, label="Predicted Enrollment")
    plt.xlabel("Time")
    plt.ylabel("Patients Enrolled")
    plt.title("Enrollment Forecast (LSTM)")
    plt.legend()

    plt.savefig(f"{PLOTS_DIR}/enrollment_forecast.png")
    plt.close()

    print("✔ Enrollment forecast metrics saved")
    print("✔ Enrollment forecast plot saved")
    print("\n✔ Enrollment forecasting complete.")