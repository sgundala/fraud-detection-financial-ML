"""Centralized configuration for the fraud detection pipeline."""

# Database
DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "user": "ml_admin",
    "password": "ml_secure_2024",
    "dbname": "ML",
}
DB_TABLE = "projects.fraud_ml_test_online"

# Feature engineering
HIGH_RISK_CATEGORIES = [
    "electronics", "gift_cards", "wire_transfer", "jewelry", "crypto_exchange",
]
ODD_HOURS_RANGE = (0, 6)  # midnight to 6 AM

# Model
MODEL_DIR = "models/"
SCALE_POS_WEIGHT = 199  # 995 / 5
SMOTE_TARGET_FRAUD = 50  # oversample fraud count for SMOTE

# Decision thresholds
THRESHOLD_REVIEW = 0.3   # >= this -> REVIEW
THRESHOLD_DECLINE = 0.7  # >= this -> DECLINE
