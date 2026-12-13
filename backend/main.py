import json
import os
import sys
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "ml"))

from predictor import FraudPredictor
from simulator import generate_batch

METRICS_PATH = os.path.join(BASE_DIR, "artifacts", "metrics.json")

app = FastAPI(title="SentinelPay Fraud API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = FraudPredictor()


class Transaction(BaseModel):
    transaction_id: str = ""
    amount: float = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    merchant_risk: float = Field(ge=0, le=1)
    distance_from_home_km: float = Field(ge=0)
    txns_last_hour: int = Field(ge=0)
    is_foreign: int = Field(ge=0, le=1)
    new_device: int = Field(ge=0, le=1)
    account_age_days: int = Field(ge=0)


@app.get("/")
def root():
    return {"service": "SentinelPay Fraud API", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(transaction: Transaction):
    data = dict(transaction)
    result = predictor.predict(data)
    result["transaction_id"] = data["transaction_id"]
    return result


@app.get("/simulate")
def simulate(count: int = Query(10, ge=1, le=50), attack: Optional[str] = None):
    transactions = []
    for transaction in generate_batch(count, attack):
        result = predictor.predict(transaction)
        transactions.append({**result, **transaction})
    return {"transactions": transactions}


@app.get("/metrics")
def metrics():
    if not os.path.exists(METRICS_PATH):
        raise HTTPException(status_code=404, detail="metrics.json not found")
    with open(METRICS_PATH, encoding="utf-8") as file:
        return json.load(file)


from pydantic import BaseModel, ConfigDict
from gemini_explainer import generate_fraud_brief


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    amount: float = 1250.0
    decision: str = "BLOCKED"
    risk_score: float = 0.94
    reasons: list[str] = ["Impossible travel velocity", "Unusual cash-out amount"]


@app.post("/explain")
def explain_transaction(req: ExplainRequest):
    return {"ai_summary": generate_fraud_brief(req.model_dump())}