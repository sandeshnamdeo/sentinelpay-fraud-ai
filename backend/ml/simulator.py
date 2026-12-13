import random
import uuid


def make_transaction(attack_type, amount, hour, merchant_risk, distance, txns, foreign, device, age):
    return {
        "transaction_id": "TXN-" + uuid.uuid4().hex[:10].upper(),
        "attack_type": attack_type,
        "amount": round(amount, 2),
        "hour": hour,
        "merchant_risk": round(merchant_risk, 3),
        "distance_from_home_km": round(distance, 2),
        "txns_last_hour": txns,
        "is_foreign": foreign,
        "new_device": device,
        "account_age_days": age,
    }


def normal():
    return make_transaction(
        "normal",
        amount=random.uniform(5, 250),
        hour=random.randint(8, 22),
        merchant_risk=random.uniform(0.0, 0.4),
        distance=random.uniform(0, 30),
        txns=random.randint(0, 3),
        foreign=1 if random.random() < 0.05 else 0,
        device=1 if random.random() < 0.05 else 0,
        age=random.randint(180, 3000),
    )


def card_testing():
    return make_transaction(
        "card_testing",
        amount=random.uniform(0.5, 5),
        hour=random.randint(0, 5),
        merchant_risk=random.uniform(0.6, 0.95),
        distance=random.uniform(20, 500),
        txns=random.randint(8, 20),
        foreign=random.randint(0, 1),
        device=1,
        age=random.randint(30, 1000),
    )


def account_takeover():
    return make_transaction(
        "account_takeover",
        amount=random.uniform(800, 3000),
        hour=random.randint(0, 4),
        merchant_risk=random.uniform(0.6, 0.95),
        distance=random.uniform(1000, 8000),
        txns=random.randint(2, 6),
        foreign=1,
        device=1,
        age=random.randint(365, 3000),
    )


def large_cashout():
    return make_transaction(
        "large_cashout",
        amount=random.uniform(3000, 10000),
        hour=random.randint(0, 23),
        merchant_risk=random.uniform(0.7, 1.0),
        distance=random.uniform(10, 300),
        txns=random.randint(1, 5),
        foreign=random.randint(0, 1),
        device=1,
        age=random.randint(1, 30),
    )


def geo_impossibility():
    return make_transaction(
        "geo_impossibility",
        amount=random.uniform(100, 1500),
        hour=random.randint(0, 23),
        merchant_risk=random.uniform(0.5, 0.9),
        distance=random.uniform(3000, 12000),
        txns=random.randint(4, 10),
        foreign=1,
        device=random.randint(0, 1),
        age=random.randint(90, 2000),
    )


ATTACKS = {
    "card_testing": card_testing,
    "account_takeover": account_takeover,
    "large_cashout": large_cashout,
    "geo_impossibility": geo_impossibility,
}


def generate_batch(size=10, attack=None):
    if attack in ATTACKS:
        return [ATTACKS[attack]() for _ in range(size)]

    batch = []
    for _ in range(size):
        if random.random() < 0.15:
            batch.append(random.choice(list(ATTACKS.values()))())
        else:
            batch.append(normal())
    return batch


if __name__ == "__main__":
    from predictor import FraudPredictor

    predictor = FraudPredictor()
    for create in [normal] + list(ATTACKS.values()):
        transaction = create()
        result = predictor.predict(transaction)
        print(transaction["attack_type"], result["risk_score"], result["decision"])