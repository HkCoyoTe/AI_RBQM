"""
Synthetic Clinical Trial Data Generator
---------------------------------------
Purpose:
Generate realistic, RBQM-aligned synthetic datasets representing
clinical trial operations across sites, patients, enrollment,
queries, and quality risk signals.

Why synthetic data?
- Real clinical data is restricted
- Regulators accept validated synthetic simulations
- Enables reproducibility and benchmarking

Outputs:
- site_level_data.csv
- enrollment_time_series.csv
- query_data.csv
"""

import numpy as np
import pandas as pd
import os

# -----------------------------
# Configuration
# -----------------------------
RANDOM_SEED = 42
NUM_SITES = 50
NUM_MONTHS = 12
QUERIES_PER_SITE = (50, 300)

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(RANDOM_SEED)

# -----------------------------
# 1. Site-Level Operational Data
# -----------------------------
def generate_site_level_data():
    data = []

    for site_id in range(1, NUM_SITES + 1):
        enrollment_rate = np.random.uniform(2, 15)
        protocol_deviations = np.random.poisson(lam=5)
        avg_query_resolution_days = np.random.uniform(3, 25)
        sdv_completion_rate = np.random.uniform(0.7, 1.0)
        adverse_event_rate = np.random.uniform(0.01, 0.15)

        # Hidden risk logic (ground truth)
        risk_flag = int(
            (protocol_deviations > 8)
            or (avg_query_resolution_days > 18)
            or (sdv_completion_rate < 0.8)
        )

        data.append([
            site_id,
            enrollment_rate,
            protocol_deviations,
            avg_query_resolution_days,
            sdv_completion_rate,
            adverse_event_rate,
            risk_flag
        ])

    columns = [
        "site_id",
        "enrollment_rate",
        "protocol_deviations",
        "avg_query_resolution_days",
        "sdv_completion_rate",
        "adverse_event_rate",
        "high_risk_label"
    ]

    df = pd.DataFrame(data, columns=columns)
    df.to_csv(os.path.join(OUTPUT_DIR, "site_level_data.csv"), index=False)
    print("✔ site_level_data.csv generated")

# -----------------------------
# 2. Enrollment Time-Series Data
# -----------------------------
def generate_enrollment_time_series():
    records = []

    for site_id in range(1, NUM_SITES + 1):
        base_rate = np.random.uniform(3, 12)

        for month in range(1, NUM_MONTHS + 1):
            seasonal_effect = np.sin(month / 12 * 2 * np.pi)
            noise = np.random.normal(0, 1)

            enrollment = max(
                0,
                int(base_rate + seasonal_effect + noise)
            )

            records.append([
                site_id,
                month,
                enrollment
            ])

    df = pd.DataFrame(
        records,
        columns=["site_id", "month", "patients_enrolled"]
    )

    df.to_csv(
        os.path.join(OUTPUT_DIR, "enrollment_time_series.csv"),
        index=False
    )
    print("✔ enrollment_time_series.csv generated")

# -----------------------------
# 3. Query & Monitoring Data
# -----------------------------
def generate_query_data():
    query_texts = [
        "Missing visit date",
        "Protocol deviation reported",
        "Adverse event not followed up",
        "Inconsistent lab value",
        "Late data entry",
        "Missing informed consent",
        "Incorrect dosing recorded"
    ]

    severity_map = {
        "Low": 0,
        "Medium": 1,
        "High": 2
    }

    records = []

    for site_id in range(1, NUM_SITES + 1):
        num_queries = np.random.randint(
            QUERIES_PER_SITE[0],
            QUERIES_PER_SITE[1]
        )

        for _ in range(num_queries):
            text = np.random.choice(query_texts)

            severity = np.random.choice(
                ["Low", "Medium", "High"],
                p=[0.5, 0.3, 0.2]
            )

            resolution_days = np.random.randint(1, 30)

            records.append([
                site_id,
                text,
                severity,
                severity_map[severity],
                resolution_days
            ])

    df = pd.DataFrame(
        records,
        columns=[
            "site_id",
            "query_text",
            "severity_label",
            "severity_encoded",
            "resolution_days"
        ]
    )

    df.to_csv(
        os.path.join(OUTPUT_DIR, "query_data.csv"),
        index=False
    )
    print("✔ query_data.csv generated")

# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    print("Generating synthetic clinical trial datasets...\n")

    generate_site_level_data()
    generate_enrollment_time_series()
    generate_query_data()

    print("\nAll synthetic datasets generated successfully.")
