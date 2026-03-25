# Fraud Detection ML Pipeline

Real-time fraud detection system using XGBoost, trained on synthetic transaction data. Scores incoming transactions via a FastAPI endpoint and returns a fraud probability with an APPROVE / REVIEW / DECLINE decision.

**Current status:** Proof-of-concept trained on 1,000 synthetic transactions (5 fraud). Not production-grade — see [Path to Production](#path-to-production) below.

## Project Structure

```
fraud_detection/
├── config.py                  # DB credentials, feature params, thresholds
├── docker-compose.yml         # PostgreSQL 16 on port 5433
├── init.sql                   # Creates the projects schema
├── generate_fraud_data.py     # Synthetic data generator (1,000 txns)
├── eda.ipynb                  # Exploratory data analysis notebook
├── requirements.txt
├── pipeline/
│   ├── db.py                  # DB connection pool + queries
│   ├── features.py            # Feature engineering (batch + single-txn)
│   ├── evaluate.py            # PR-AUC, threshold tuning, PR curve plot
│   └── train.py               # SMOTE-Tomek + XGBoost training
├── api/
│   ├── schemas.py             # Pydantic request/response models
│   └── app.py                 # FastAPI app with /predict endpoint
└── models/                    # Generated artifacts (git-ignored)
    ├── model.joblib
    ├── feature_artifacts.joblib
    ├── metadata.json
    └── pr_curve.png
```

## Setup

### 1. Start PostgreSQL

```bash
docker compose up -d
```

Runs Postgres 16 on `localhost:5433` (db=`ML`, user=`ml_admin`).

### 2. Create the virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Generate synthetic data

```bash
python generate_fraud_data.py
```

Inserts 1,000 transactions (995 legit, 5 fraud) into `projects.fraud_ml_test_online`.

### 4. Train the model

```bash
python -m pipeline.train
```

Runs 5-fold stratified CV with SMOTE-Tomek oversampling, trains the final XGBoost model, and saves artifacts to `models/`.

### 5. Start the API

```bash
uvicorn api.app:app --reload --port 8000
```

### 6. Score a transaction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TXN-TEST-001",
    "customer_id": "CUST-124240",
    "card_last4": "4532",
    "amount": 9500.00,
    "merchant_name": "CryptoSwap Global",
    "merchant_category": "crypto_exchange",
    "city": "Lagos",
    "state": "",
    "country": "NG",
    "transaction_time": "2026-03-25T03:15:00"
  }'
```

Response:

```json
{
  "transaction_id": "TXN-TEST-001",
  "fraud_probability": 0.9832,
  "is_fraud": true,
  "risk_level": "HIGH",
  "decision": "DECLINE",
  "model_version": "2026-03-24T14:59:43",
  "features_used": { ... }
}
```

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/predict` | POST | Score a transaction — returns fraud probability and decision |
| `/health` | GET | Service health check |
| `/model/info` | GET | Model metadata, feature importances, threshold |

## Features Used (13)

| Feature | Top importance |
|---|---|
| `cust_unique_countries` | 43.2% |
| `cust_std_amount` | 28.4% |
| `cust_avg_amount` | 11.7% |
| `hour` | 7.3% |
| `merchant_category_encoded` | 3.6% |
| `log_amount`, `cust_amount_deviation`, `amount`, `is_international`, `cust_txn_count`, `amount_zscore`, `is_odd_hours`, `is_high_risk_category` | < 3% each |

## Known Limitations

- **Tiny dataset** — 1,000 transactions with only 5 fraud cases. Model learns the 3 obvious fraud patterns (high amount + international + odd hours) but cannot catch the 2 stealth fraud cases that look identical to legitimate transactions.
- **Synthetic data** — real fraud patterns are far more varied and subtle.
- **No velocity features** — transaction frequency, time-since-last, rapid geo-changes are not captured.
- **Hardcoded DB credentials** — `config.py` has plaintext passwords (acceptable for local dev only).

## Path to Production

This PoC demonstrates the end-to-end pipeline. To make it production-grade:

### Step 1: Get real data at scale
- Partner with payment processors or use labeled chargeback data (target: 100K+ transactions, 1K+ confirmed fraud).
- Add behavioral signals: device fingerprint, IP geolocation, transaction velocity, session data.

### Step 2: Retrain and validate
- Retrain locally or in a SageMaker notebook with the larger dataset.
- Proper train/validation/holdout split with time-based ordering (no future leakage).
- Hyperparameter tuning via SageMaker Automatic Model Tuning.

### Step 3: Register in SageMaker Model Registry
- Package `model.tar.gz` (model + feature artifacts) and upload to S3.
- Register as a Model Package with approval workflow (`PendingManualApproval` → `Approved`).

### Step 4: Deploy to a SageMaker Real-Time Endpoint
- Use a custom inference container or the built-in XGBoost container with a custom `inference.py`.
- Configure auto-scaling on `InvocationsPerInstance`.

### Step 5: Production data layer
- Migrate PostgreSQL to **RDS / Aurora**.
- Add **ElastiCache (Redis)** for sub-ms customer aggregate lookups.
- Put **API Gateway** in front of the endpoint for auth, rate limiting, and request validation.

### Step 6: CI/CD and monitoring
- **SageMaker Pipelines** for automated retrain → evaluate → register.
- **Model Monitor** for data drift and model quality degradation.
- **CloudWatch** dashboards and alarms on latency, error rate, and fraud rate trends.
- Champion/Challenger deployment pattern for safe model rollouts.
