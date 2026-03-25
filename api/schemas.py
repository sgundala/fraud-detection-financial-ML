"""Pydantic request/response models for the prediction API."""

from datetime import datetime
from pydantic import BaseModel


class TransactionRequest(BaseModel):
    transaction_id: str
    customer_id: str
    card_last4: str
    amount: float
    merchant_name: str
    merchant_category: str
    city: str
    state: str
    country: str
    transaction_time: datetime

    model_config = {"json_schema_extra": {
        "examples": [{
            "transaction_id": "TXN-999001",
            "customer_id": "CUST-124240",
            "card_last4": "****-****-****-7890",
            "amount": 8500.00,
            "merchant_name": "Coinbase",
            "merchant_category": "crypto_exchange",
            "city": "Lagos",
            "state": "LG",
            "country": "NG",
            "transaction_time": "2025-11-15T03:22:00",
        }]
    }}


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    risk_level: str       # LOW, MEDIUM, HIGH
    decision: str         # APPROVE, REVIEW, DECLINE
    model_version: str
    features_used: dict
