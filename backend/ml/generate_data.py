import os

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_ROWS = 50_000
FRAUD_RATE = 0.02

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "transactions.csv")


def build_normal(n):
    risky_share = int(n * 0.10)
    typical_share = n - risky_share

    typical = pd.DataFrame({
        "amount": RNG.lognormal(mean=3.5, sigma=0.8, size=typical_share),
        "hour": RNG.integers(7, 23, size=typical_share),
        "merchant_risk": RNG.uniform(0.0, 0.4, size=typical_share),
        "distance_from_home_km": RNG.exponential(scale=8.0, size=typical_share),
        "txns_last_hour": RNG.poisson(lam=1.0, size=typical_share),
        "is_foreign": RNG.binomial(1, 0.02, size=typical_share),
        "new_device": RNG.binomial(1, 0.05, size=typical_share),
        "account_age_days": RNG.integers(30, 3000, size=typical_share),
        "is_fraud": np.zeros(typical_share, dtype=int),
    })

    risky = pd.DataFrame({
        "amount": RNG.lognormal(mean=5.0, sigma=0.9, size=risky_share),
        "hour": RNG.integers(20, 24, size=risky_share),
        "merchant_risk": RNG.uniform(0.2, 0.7, size=risky_share),
        "distance_from_home_km": RNG.exponential(scale=40.0, size=risky_share),
        "txns_last_hour": RNG.poisson(lam=2.0, size=risky_share),
        "is_foreign": RNG.binomial(1, 0.15, size=risky_share),
        "new_device": RNG.binomial(1, 0.25, size=risky_share),
        "account_age_days": RNG.integers(30, 1500, size=risky_share),
        "is_fraud": np.zeros(risky_share, dtype=int),
    })

    return pd.concat([typical, risky], ignore_index=True)


def build_fraud(n):
    stealthy_share = int(n * 0.30)
    cashout_share = int(n * 0.15)
    obvious_share = n - stealthy_share - cashout_share

    obvious = pd.DataFrame({
        "amount": RNG.lognormal(mean=6.0, sigma=0.9, size=obvious_share),
        "hour": RNG.integers(0, 6, size=obvious_share),
        "merchant_risk": RNG.uniform(0.5, 1.0, size=obvious_share),
        "distance_from_home_km": RNG.exponential(scale=120.0, size=obvious_share),
        "txns_last_hour": RNG.poisson(lam=5.0, size=obvious_share),
        "is_foreign": RNG.binomial(1, 0.6, size=obvious_share),
        "new_device": RNG.binomial(1, 0.7, size=obvious_share),
        "account_age_days": RNG.integers(1, 400, size=obvious_share),
        "is_fraud": np.ones(obvious_share, dtype=int),
    })

    stealthy = pd.DataFrame({
        "amount": RNG.lognormal(mean=3.8, sigma=0.8, size=stealthy_share),
        "hour": RNG.integers(9, 22, size=stealthy_share),
        "merchant_risk": RNG.uniform(0.1, 0.6, size=stealthy_share),
        "distance_from_home_km": RNG.exponential(scale=12.0, size=stealthy_share),
        "txns_last_hour": RNG.poisson(lam=1.5, size=stealthy_share),
        "is_foreign": RNG.binomial(1, 0.1, size=stealthy_share),
        "new_device": RNG.binomial(1, 0.3, size=stealthy_share),
        "account_age_days": RNG.integers(20, 2000, size=stealthy_share),
        "is_fraud": np.ones(stealthy_share, dtype=int),
    })

    cashout = pd.DataFrame({
        "amount": RNG.lognormal(mean=8.4, sigma=0.5, size=cashout_share),
        "hour": RNG.integers(0, 24, size=cashout_share),
        "merchant_risk": RNG.uniform(0.6, 1.0, size=cashout_share),
        "distance_from_home_km": RNG.exponential(scale=100.0, size=cashout_share),
        "txns_last_hour": RNG.poisson(lam=2.0, size=cashout_share),
        "is_foreign": RNG.binomial(1, 0.4, size=cashout_share),
        "new_device": RNG.binomial(1, 0.85, size=cashout_share),
        "account_age_days": RNG.integers(1, 60, size=cashout_share),
        "is_fraud": np.ones(cashout_share, dtype=int),
    })

    return pd.concat([obvious, stealthy, cashout], ignore_index=True)


def generate():
    n_fraud = int(N_ROWS * FRAUD_RATE)
    n_normal = N_ROWS - n_fraud

    df = pd.concat([build_normal(n_normal), build_fraud(n_fraud)], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df["amount"] = df["amount"].round(2)
    df["distance_from_home_km"] = df["distance_from_home_km"].round(2)
    df["merchant_risk"] = df["merchant_risk"].round(3)
    df.insert(0, "transaction_id", [f"TXN{i:07d}" for i in range(len(df))])
    return df


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = generate()
    data.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(data)} transactions to {OUTPUT_PATH}")
    print(f"Fraud transactions: {int(data['is_fraud'].sum())}")