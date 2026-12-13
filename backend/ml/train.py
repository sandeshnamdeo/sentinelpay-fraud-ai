import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "transactions.csv")
ARTIFACT_DIR = os.path.join(BASE_DIR, "..", "artifacts")

FEATURES = [
    "amount",
    "hour",
    "merchant_risk",
    "distance_from_home_km",
    "txns_last_hour",
    "is_foreign",
    "new_device",
    "account_age_days",
]
XGB_WEIGHT = 0.7
ISO_WEIGHT = 0.3
THRESHOLD = 0.5


def metrics_for(y_true, scores):
    predictions = (scores >= THRESHOLD).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "f1": round(float(f1_score(y_true, predictions)), 4),
        "confusion_matrix": [[int(v) for v in row] for row in matrix],
    }


def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negatives / positives,
        eval_metric="aucpr",
        random_state=42,
    )
    xgb.fit(X_train, y_train)
    xgb_scores = xgb.predict_proba(X_test)[:, 1]

    legit_train_scaled = X_train_scaled[y_train.values == 0]
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
    ).fit(legit_train_scaled)

    legit_raw = -iso.score_samples(legit_train_scaled)
    iso_min = float(np.percentile(legit_raw, 1))
    iso_max = float(np.percentile(legit_raw, 99))

    test_raw = -iso.score_samples(X_test_scaled)
    iso_scores = np.clip((test_raw - iso_min) / (iso_max - iso_min), 0, 1)

    hybrid_scores = XGB_WEIGHT * xgb_scores + ISO_WEIGHT * iso_scores

    metrics = {
        "dataset_rows": int(len(df)),
        "fraud_rows": int(y.sum()),
        "test_rows": int(len(y_test)),
        "threshold": THRESHOLD,
        "weights": {"xgboost": XGB_WEIGHT, "isolation_forest": ISO_WEIGHT},
        "iso_min": iso_min,
        "iso_max": iso_max,
        "xgboost": metrics_for(y_test, xgb_scores),
        "isolation_forest": metrics_for(y_test, iso_scores),
        "hybrid": metrics_for(y_test, hybrid_scores),
    }

    xgb.save_model(os.path.join(ARTIFACT_DIR, "xgb_model.json"))
    joblib.dump(iso, os.path.join(ARTIFACT_DIR, "iso_forest.joblib"))
    joblib.dump(scaler, os.path.join(ARTIFACT_DIR, "scaler.joblib"))
    with open(os.path.join(ARTIFACT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete. Hybrid PR-AUC:", metrics["hybrid"]["pr_auc"])
    print("Hybrid ROC-AUC:", metrics["hybrid"]["roc_auc"])
    print("Hybrid F1:", metrics["hybrid"]["f1"])


if __name__ == "__main__":
    main()
