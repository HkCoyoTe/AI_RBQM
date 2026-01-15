"""
BERT-Based Query Classification for RBQM
---------------------------------------
Purpose:
Automatically classify monitoring queries by severity
to prioritize CRA review and reduce manual effort.

Inputs:
- data/query_data.csv

Outputs:
- results/metrics/query_metrics.json
- results/plots/query_confusion_matrix.png
"""

import os
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification
)

DATA_DIR = "data"
METRICS_DIR = "results/metrics"
PLOTS_DIR = "results/plots"

os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------
# 1. Load Query Data
# -------------------------------------------------
def load_data():
    df = pd.read_csv(f"{DATA_DIR}/query_data.csv")
    return df["query_text"].values, df["severity_encoded"].values


# -------------------------------------------------
# 2. Train-Test Split
# -------------------------------------------------
def split_data(texts, labels):
    return train_test_split(
        texts, labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )


# -------------------------------------------------
# 3. Tokenization
# -------------------------------------------------
def tokenize(tokenizer, texts):
    return tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        return_tensors="pt"
    )


# -------------------------------------------------
# 4. Train Model
# -------------------------------------------------
def train_model(model, optimizer, loss_fn, inputs, labels):
    model.train()
    optimizer.zero_grad()

    outputs = model(**inputs, labels=labels)
    loss = outputs.loss

    loss.backward()
    optimizer.step()

    return loss.item()


# -------------------------------------------------
# Main Execution
# -------------------------------------------------
if __name__ == "__main__":
    print("Running BERT query classification...\n")

    texts, labels = load_data()
    X_train, X_test, y_train, y_test = split_data(texts, labels)

    tokenizer = DistilBertTokenizerFast.from_pretrained(
        "distilbert-base-uncased"
    )

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=3
    ).to(DEVICE)

    train_enc = tokenize(tokenizer, X_train)
    test_enc = tokenize(tokenizer, X_test)

    y_train_tensor = torch.tensor(y_train).to(DEVICE)
    y_test_tensor = torch.tensor(y_test).to(DEVICE)

    train_enc = {k: v.to(DEVICE) for k, v in train_enc.items()}
    test_enc = {k: v.to(DEVICE) for k, v in test_enc.items()}

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    # Single epoch (demo-grade, reproducible)
    loss = train_model(
        model,
        optimizer,
        torch.nn.CrossEntropyLoss(),
        train_enc,
        y_train_tensor
    )

    # Evaluation
    model.eval()
    with torch.no_grad():
        outputs = model(**test_enc)
        preds = torch.argmax(outputs.logits, dim=1)

    preds = preds.cpu().numpy()

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    cm = confusion_matrix(y_test, preds)

    # Save metrics
    metrics = {
        "accuracy": acc,
        "f1_score": f1
    }

    with open(f"{METRICS_DIR}/query_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # Plot confusion matrix
    plt.figure()
    plt.imshow(cm)
    plt.title("Query Severity Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.colorbar()

    plt.savefig(f"{PLOTS_DIR}/query_confusion_matrix.png")
    plt.close()

    print("✔ Query classification metrics saved")
    print("✔ Confusion matrix saved")
    print("\n✔ Query classification complete.")