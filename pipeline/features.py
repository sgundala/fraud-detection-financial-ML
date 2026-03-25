"""Feature engineering for batch training and single-transaction inference."""

import numpy as np
import pandas as pd
import joblib
import os

from config import HIGH_RISK_CATEGORIES, ODD_HOURS_RANGE, MODEL_DIR

FEATURE_COLUMNS = [
    "amount", "log_amount", "amount_zscore",
    "hour", "is_odd_hours",
    "is_international", "is_high_risk_category",
    "merchant_category_encoded",
    "cust_avg_amount", "cust_std_amount", "cust_amount_deviation",
    "cust_txn_count", "cust_unique_countries",
]

# Ordered list of all merchant categories for encoding
CATEGORY_ORDER = [
    "grocery", "restaurant", "gas_station", "retail", "online",
    "electronics", "gift_cards", "wire_transfer", "jewelry", "crypto_exchange",
]
CATEGORY_MAP = {cat: i for i, cat in enumerate(CATEGORY_ORDER)}


# ---------------------------------------------------------------------------
# Batch mode (training)
# ---------------------------------------------------------------------------

def engineer_features_batch(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute all features for the full dataframe.

    Returns (features_df, artifacts) where artifacts contains stats
    needed for single-transaction inference.
    """
    out = pd.DataFrame(index=df.index)

    # --- Direct features ---
    out["amount"] = df["amount"].astype(float)
    out["log_amount"] = np.log1p(out["amount"])

    amount_mean = out["amount"].mean()
    amount_std = out["amount"].std()
    out["amount_zscore"] = (out["amount"] - amount_mean) / amount_std

    ts = pd.to_datetime(df["transaction_time"])
    out["hour"] = ts.dt.hour
    out["is_odd_hours"] = out["hour"].between(
        ODD_HOURS_RANGE[0], ODD_HOURS_RANGE[1] - 1
    ).astype(int)

    out["is_international"] = (df["country"] != "US").astype(int)

    out["is_high_risk_category"] = df["merchant_category"].isin(
        HIGH_RISK_CATEGORIES
    ).astype(int)

    out["merchant_category_encoded"] = (
        df["merchant_category"].map(CATEGORY_MAP).fillna(-1).astype(int)
    )

    # --- Customer aggregates ---
    cust = df.groupby("customer_id").agg(
        cust_avg_amount=("amount", "mean"),
        cust_std_amount=("amount", "std"),
        cust_txn_count=("amount", "count"),
        cust_unique_countries=("country", "nunique"),
    )
    cust["cust_std_amount"] = cust["cust_std_amount"].fillna(0)

    merged = df[["customer_id"]].merge(cust, on="customer_id", how="left")
    out["cust_avg_amount"] = merged["cust_avg_amount"].values
    out["cust_std_amount"] = merged["cust_std_amount"].values
    out["cust_txn_count"] = merged["cust_txn_count"].values
    out["cust_unique_countries"] = merged["cust_unique_countries"].values

    out["cust_amount_deviation"] = (
        (out["amount"] - out["cust_avg_amount"])
        / out["cust_std_amount"].replace(0, 1)
    )

    artifacts = {
        "amount_mean": amount_mean,
        "amount_std": amount_std,
        "category_map": CATEGORY_MAP,
    }

    return out[FEATURE_COLUMNS], artifacts


# ---------------------------------------------------------------------------
# Single-transaction mode (inference)
# ---------------------------------------------------------------------------

def engineer_features_single(txn: dict, customer_history: pd.DataFrame) -> np.ndarray:
    """Compute features for one transaction + its customer history.

    Returns a 1-D numpy array aligned with FEATURE_COLUMNS.
    """
    artifacts = load_artifacts()
    amount = float(txn["amount"])
    ts = pd.to_datetime(txn["transaction_time"])
    hour = ts.hour

    log_amount = np.log1p(amount)
    amount_zscore = (amount - artifacts["amount_mean"]) / artifacts["amount_std"]
    is_odd = int(ODD_HOURS_RANGE[0] <= hour < ODD_HOURS_RANGE[1])
    is_intl = int(txn["country"] != "US")
    is_high_risk = int(txn["merchant_category"] in HIGH_RISK_CATEGORIES)
    cat_encoded = artifacts["category_map"].get(txn["merchant_category"], -1)

    # Customer aggregates — include the current transaction to match
    # batch training where aggregates include the row being scored.
    if len(customer_history) > 0:
        all_amounts = pd.concat([
            customer_history["amount"].astype(float),
            pd.Series([amount]),
        ], ignore_index=True)
        all_countries = pd.concat([
            customer_history["country"],
            pd.Series([txn["country"]]),
        ], ignore_index=True)
    else:
        all_amounts = pd.Series([amount])
        all_countries = pd.Series([txn["country"]])

    cust_avg = all_amounts.mean()
    cust_std = all_amounts.std()
    if pd.isna(cust_std):
        cust_std = 0.0
    cust_count = len(all_amounts)
    cust_countries = all_countries.nunique()

    cust_deviation = (amount - cust_avg) / max(cust_std, 1.0)

    return np.array([
        amount, log_amount, amount_zscore,
        hour, is_odd,
        is_intl, is_high_risk,
        cat_encoded,
        cust_avg, cust_std, cust_deviation,
        cust_count, cust_countries,
    ]).reshape(1, -1)


# ---------------------------------------------------------------------------
# Artifact persistence
# ---------------------------------------------------------------------------

def save_artifacts(artifacts: dict):
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(artifacts, os.path.join(MODEL_DIR, "feature_artifacts.joblib"))


def load_artifacts() -> dict:
    return joblib.load(os.path.join(MODEL_DIR, "feature_artifacts.joblib"))
