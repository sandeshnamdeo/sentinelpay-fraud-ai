import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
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
BLOCK_THRESHOLD = 0.7


class FraudPredictor:
    def __init__(self):
        self.model = XGBClassifier()
        self.model.load_model(os.path.join(ARTIFACT_DIR, "xgb_model.json"))
        self.iso = joblib.load(os.path.join(ARTIFACT_DIR, "iso_forest.joblib"))
        self.scaler = joblib.load(os.path.join(ARTIFACT_DIR, "scaler.joblib"))

        with open(os.path.join(ARTIFACT_DIR, "metrics.json")) as f:
            metrics = json.load(f)

        self.xgb_weight = metrics["weights"]["xgboost"]
        self.iso_weight = metrics["weights"]["isolation_forest"]
        self.iso_min = metrics["iso_min"]
        self.iso_max = metrics["iso_max"]
        self.review_threshold = metrics["threshold"]

        self.explainer = shap.TreeExplainer(self.model)

    def _to_frame(self, transaction):
        row = {name: float(transaction[name]) for name in FEATURES}
        return pd.DataFrame([row], columns=FEATURES)

    def _decide(self, risk_score):
        if risk_score >= BLOCK_THRESHOLD:
            return "BLOCK"
        if risk_score >= self.review_threshold:
            return "REVIEW"
        return "APPROVE"

    def predict(self, transaction):
        start = time.perf_counter()
        frame = self._to_frame(transaction)

        xgb_score = float(self.model.predict_proba(frame)[0, 1])

        scaled = self.scaler.transform(frame)
        raw_anomaly = float(-self.iso.score_samples(scaled)[0])
        iso_score = float(np.clip((raw_anomaly - self.iso_min) / (self.iso_max - self.iso_min), 0, 1))

        risk_score = self.xgb_weight * xgb_score + self.iso_weight * iso_score

        shap_values = np.asarray(self.explainer.shap_values(frame))
        if shap_values.ndim == 3:
            shap_values = shap_values[1]
        contributions = shap_values[0]

        ranked = sorted(
            zip(FEATURES, contributions),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:5]
        top_factors = [
            {
                "feature": name,
                "impact": round(float(value), 4),
                "direction": "increases risk" if value > 0 else "lowers risk",
            }
            for name, value in ranked
        ]

        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return {
            "transaction_id": transaction.get("transaction_id", ""),
            "risk_score": round(risk_score, 4),
            "decision": self._decide(risk_score),
            "xgboost_score": round(xgb_score, 4),
            "isolation_score": round(iso_score, 4),
            "top_factors": top_factors,
            "latency_ms": latency_ms,
        }


if __name__ == "__main__":
    predictor = FraudPredictor()
    sample = {
        "amount": 4500,
        "hour": 2,
        "merchant_risk": 0.9,
        "distance_from_home_km": 300,
        "txns_last_hour": 6,
        "is_foreign": 1,
        "new_device": 1,
        "account_age_days": 40,
    }
    print(json.dumps(predictor.predict(sample), indent=2))
