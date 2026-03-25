"""
Generate 1000 synthetic financial transactions for fraud detection ML.

Distribution:
- 1000 total transactions, 0.5% fraud (5 fraudulent)
- ~1/3 of fraud (2) have normal-looking patterns (stealth fraud)
- ~2% of legitimate (20) have suspicious characteristics (false-positive bait)
- Remaining legitimate (975) are clean normal transactions
"""

import random
import math
import datetime
import psycopg2
from psycopg2.extras import execute_values

random.seed(42)

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------
COMMON_US_CITIES = [
    ("New York", "NY", "US"), ("Los Angeles", "CA", "US"),
    ("Chicago", "IL", "US"), ("Houston", "TX", "US"),
    ("Phoenix", "AZ", "US"), ("Philadelphia", "PA", "US"),
    ("San Antonio", "TX", "US"), ("San Diego", "CA", "US"),
    ("Dallas", "TX", "US"), ("Austin", "TX", "US"),
    ("Jacksonville", "FL", "US"), ("San Jose", "CA", "US"),
    ("Columbus", "OH", "US"), ("Charlotte", "NC", "US"),
    ("Denver", "CO", "US"), ("Seattle", "WA", "US"),
    ("Portland", "OR", "US"), ("Nashville", "TN", "US"),
    ("Atlanta", "GA", "US"), ("Miami", "FL", "US"),
]

UNUSUAL_LOCATIONS = [
    ("Lagos", "LG", "NG"), ("Kyiv", "KY", "UA"),
    ("Bucharest", "BU", "RO"), ("Minsk", "MI", "BY"),
    ("Karachi", "KA", "PK"), ("Tirana", "TI", "AL"),
    ("Phnom Penh", "PP", "KH"), ("Chisinau", "CH", "MD"),
    ("Port Harcourt", "PH", "NG"), ("Odessa", "OD", "UA"),
]

NORMAL_MERCHANTS = {
    "grocery": [
        "Whole Foods Market", "Trader Joe's", "Kroger", "Safeway",
        "Publix", "Aldi", "HEB Grocery", "Costco Wholesale",
    ],
    "restaurant": [
        "Chipotle Mexican Grill", "Olive Garden", "Panera Bread",
        "Chick-fil-A", "Starbucks", "McDonald's", "Subway",
        "The Cheesecake Factory",
    ],
    "gas_station": [
        "Shell", "Chevron", "BP", "ExxonMobil",
        "Costco Gas", "Circle K", "Speedway",
    ],
    "retail": [
        "Target", "Walmart", "Nordstrom", "Macy's",
        "TJ Maxx", "Home Depot", "Lowe's",
    ],
    "online": [
        "Amazon.com", "Netflix", "Spotify", "Apple.com",
        "Uber", "Lyft", "DoorDash", "Instacart",
    ],
}

SUSPICIOUS_MERCHANTS = {
    "electronics": [
        "BestBuy Electronics", "Micro Center", "Newegg.com",
    ],
    "gift_cards": [
        "Gift Card Mall", "CardCash", "GiftCards.com",
    ],
    "wire_transfer": [
        "Western Union", "MoneyGram", "Remitly",
    ],
    "jewelry": [
        "Tiffany & Co.", "Kay Jewelers", "Zales",
    ],
    "crypto_exchange": [
        "Coinbase", "Binance US", "Kraken",
    ],
}

NORMAL_CATEGORIES = list(NORMAL_MERCHANTS.keys())
SUSPICIOUS_CATEGORIES = list(SUSPICIOUS_MERCHANTS.keys())

# Category weights for normal transactions
CATEGORY_WEIGHTS = {
    "grocery": 0.25, "restaurant": 0.22, "gas_station": 0.15,
    "retail": 0.20, "online": 0.18,
}


def lognormal_amount(mu: float, sigma: float, low: float, high: float) -> float:
    """Generate a log-normal amount clipped to [low, high]."""
    val = math.exp(random.gauss(mu, sigma))
    return round(min(max(val, low), high), 2)


def random_timestamp(hour_low: int, hour_high: int) -> datetime.datetime:
    """Random datetime within a 90-day window with hours in [hour_low, hour_high)."""
    base = datetime.datetime(2025, 10, 1)
    day_offset = random.randint(0, 89)
    hour = random.randint(hour_low, hour_high - 1)
    minute = random.randint(0, 59)
    second = random.randint(0, 59)
    return base + datetime.timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)


def pick_normal_merchant():
    cat = random.choices(NORMAL_CATEGORIES, weights=[CATEGORY_WEIGHTS[c] for c in NORMAL_CATEGORIES])[0]
    merchant = random.choice(NORMAL_MERCHANTS[cat])
    return merchant, cat


def pick_suspicious_merchant():
    cat = random.choice(SUSPICIOUS_CATEGORIES)
    merchant = random.choice(SUSPICIOUS_MERCHANTS[cat])
    return merchant, cat


def generate_customer_id() -> str:
    return f"CUST-{random.randint(100000, 999999)}"


def generate_card_last4() -> str:
    return f"****-****-****-{random.randint(1000, 9999)}"


# ---------------------------------------------------------------------------
# Transaction generators
# ---------------------------------------------------------------------------

def gen_normal_legit() -> dict:
    """Normal legitimate transaction — nothing suspicious."""
    city, state, country = random.choice(COMMON_US_CITIES)
    merchant, category = pick_normal_merchant()
    # Log-normal centered ~$55, most between $5-$300
    amount = lognormal_amount(mu=4.0, sigma=0.8, low=2.50, high=500.00)
    ts = random_timestamp(hour_low=7, hour_high=23)
    return {
        "amount": amount,
        "city": city, "state": state, "country": country,
        "merchant_name": merchant, "merchant_category": category,
        "transaction_time": ts,
        "is_fraud": False,
    }


def gen_suspicious_legit() -> dict:
    """Legitimate transaction that LOOKS suspicious — false positive bait.
    High amounts, unusual locations, or odd hours. But it's NOT fraud.
    """
    pattern = random.choice(["high_amount", "unusual_location", "odd_hours", "combo"])

    if pattern == "high_amount":
        city, state, country = random.choice(COMMON_US_CITIES)
        merchant, category = random.choice([pick_normal_merchant(), pick_suspicious_merchant()])
        amount = round(random.uniform(800, 4500), 2)
        ts = random_timestamp(hour_low=9, hour_high=21)
    elif pattern == "unusual_location":
        city, state, country = random.choice(UNUSUAL_LOCATIONS)
        merchant, category = pick_normal_merchant()
        amount = lognormal_amount(mu=4.0, sigma=0.7, low=10.00, high=350.00)
        ts = random_timestamp(hour_low=8, hour_high=22)
    elif pattern == "odd_hours":
        city, state, country = random.choice(COMMON_US_CITIES)
        merchant, category = pick_normal_merchant()
        amount = lognormal_amount(mu=4.0, sigma=0.8, low=5.00, high=400.00)
        ts = random_timestamp(hour_low=1, hour_high=5)
    else:  # combo
        city, state, country = random.choice(UNUSUAL_LOCATIONS)
        merchant, category = pick_suspicious_merchant()
        amount = round(random.uniform(600, 3000), 2)
        ts = random_timestamp(hour_low=1, hour_high=5)

    return {
        "amount": amount,
        "city": city, "state": state, "country": country,
        "merchant_name": merchant, "merchant_category": category,
        "transaction_time": ts,
        "is_fraud": False,
    }


def gen_suspicious_fraud() -> dict:
    """Fraud that shows classic suspicious signals — high amount, weird location, odd hours."""
    city, state, country = random.choice(UNUSUAL_LOCATIONS)
    merchant, category = pick_suspicious_merchant()
    amount = round(random.uniform(2000, 12000), 2)
    ts = random_timestamp(hour_low=1, hour_high=5)
    return {
        "amount": amount,
        "city": city, "state": state, "country": country,
        "merchant_name": merchant, "merchant_category": category,
        "transaction_time": ts,
        "is_fraud": True,
    }


def gen_stealth_fraud() -> dict:
    """Fraud that looks completely normal — the hardest to detect."""
    city, state, country = random.choice(COMMON_US_CITIES)
    merchant, category = pick_normal_merchant()
    # Typical-looking amount
    amount = lognormal_amount(mu=3.8, sigma=0.6, low=15.00, high=200.00)
    ts = random_timestamp(hour_low=9, hour_high=20)
    return {
        "amount": amount,
        "city": city, "state": state, "country": country,
        "merchant_name": merchant, "merchant_category": category,
        "transaction_time": ts,
        "is_fraud": True,
    }


# ---------------------------------------------------------------------------
# Build the dataset
# ---------------------------------------------------------------------------

def generate_all_transactions(n: int = 1000) -> list[dict]:
    n_fraud = max(1, round(n * 0.005))  # 0.5% = 5
    n_stealth_fraud = max(1, round(n_fraud / 3))  # ~1/3 of fraud = 2
    n_suspicious_fraud = n_fraud - n_stealth_fraud  # 3

    n_legit = n - n_fraud  # 995
    n_suspicious_legit = max(1, round(n_legit * 0.02))  # 2% of legit = 20
    n_normal_legit = n_legit - n_suspicious_legit  # 975

    print(f"Generating {n} transactions:")
    print(f"  Fraud total:           {n_fraud}")
    print(f"    Suspicious fraud:    {n_suspicious_fraud}")
    print(f"    Stealth fraud:       {n_stealth_fraud}")
    print(f"  Legit total:           {n_legit}")
    print(f"    Suspicious legit:    {n_suspicious_legit}")
    print(f"    Normal legit:        {n_normal_legit}")

    txns = []
    for _ in range(n_normal_legit):
        txns.append(gen_normal_legit())
    for _ in range(n_suspicious_legit):
        txns.append(gen_suspicious_legit())
    for _ in range(n_suspicious_fraud):
        txns.append(gen_suspicious_fraud())
    for _ in range(n_stealth_fraud):
        txns.append(gen_stealth_fraud())

    random.shuffle(txns)

    # Assign IDs and customer/card info
    customers = [generate_customer_id() for _ in range(200)]
    for i, txn in enumerate(txns, start=1):
        txn["transaction_id"] = f"TXN-{i:06d}"
        txn["customer_id"] = random.choice(customers)
        txn["card_last4"] = generate_card_last4()

    return txns


# ---------------------------------------------------------------------------
# Database operations
# ---------------------------------------------------------------------------

DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "user": "ml_admin",
    "password": "ml_secure_2024",
    "dbname": "ML",
}

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS projects.fraud_ml_test_online (
    transaction_id   VARCHAR(20) PRIMARY KEY,
    customer_id      VARCHAR(20) NOT NULL,
    card_last4       VARCHAR(20) NOT NULL,
    amount           NUMERIC(12, 2) NOT NULL,
    merchant_name    VARCHAR(100) NOT NULL,
    merchant_category VARCHAR(50) NOT NULL,
    city             VARCHAR(80) NOT NULL,
    state            VARCHAR(10) NOT NULL,
    country          VARCHAR(5) NOT NULL,
    transaction_time TIMESTAMP NOT NULL,
    is_fraud         BOOLEAN NOT NULL DEFAULT FALSE
);
"""

INSERT_SQL = """
INSERT INTO projects.fraud_ml_test_online
    (transaction_id, customer_id, card_last4, amount,
     merchant_name, merchant_category, city, state, country,
     transaction_time, is_fraud)
VALUES %s
ON CONFLICT (transaction_id) DO NOTHING;
"""


def load_to_postgres(txns: list[dict]):
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = True
    cur = conn.cursor()

    # Create table
    cur.execute(CREATE_TABLE_SQL)
    print("\nTable projects.fraud_ml_test_online created (or already exists).")

    # Prepare rows
    rows = [
        (
            t["transaction_id"], t["customer_id"], t["card_last4"],
            t["amount"], t["merchant_name"], t["merchant_category"],
            t["city"], t["state"], t["country"],
            t["transaction_time"], t["is_fraud"],
        )
        for t in txns
    ]

    execute_values(cur, INSERT_SQL, rows, page_size=500)
    print(f"Inserted {len(rows)} rows.")

    # Quick verification
    cur.execute("SELECT COUNT(*) FROM projects.fraud_ml_test_online;")
    total = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM projects.fraud_ml_test_online WHERE is_fraud = TRUE;")
    fraud_count = cur.fetchone()[0]
    cur.execute("SELECT ROUND(AVG(amount), 2) FROM projects.fraud_ml_test_online;")
    avg_amt = cur.fetchone()[0]
    cur.execute("SELECT ROUND(AVG(amount), 2) FROM projects.fraud_ml_test_online WHERE is_fraud = TRUE;")
    avg_fraud_amt = cur.fetchone()[0]
    cur.execute("SELECT ROUND(AVG(amount), 2) FROM projects.fraud_ml_test_online WHERE is_fraud = FALSE;")
    avg_legit_amt = cur.fetchone()[0]

    print(f"\n--- Verification ---")
    print(f"Total rows:           {total}")
    print(f"Fraud rows:           {fraud_count} ({fraud_count/total*100:.1f}%)")
    print(f"Avg amount (all):     ${avg_amt}")
    print(f"Avg amount (fraud):   ${avg_fraud_amt}")
    print(f"Avg amount (legit):   ${avg_legit_amt}")

    # Show sample fraud rows
    cur.execute("""
        SELECT transaction_id, amount, merchant_name, city, country,
               transaction_time::text, is_fraud
        FROM projects.fraud_ml_test_online
        WHERE is_fraud = TRUE
        ORDER BY amount DESC;
    """)
    print(f"\nAll fraud transactions:")
    print(f"{'TXN ID':<14} {'Amount':>10} {'Merchant':<28} {'City':<18} {'Country':<5} {'Time'}")
    print("-" * 105)
    for row in cur.fetchall():
        print(f"{row[0]:<14} ${row[1]:>9,.2f} {row[2]:<28} {row[3]:<18} {row[4]:<5} {row[5]}")

    cur.close()
    conn.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    txns = generate_all_transactions(1000)
    load_to_postgres(txns)
    print("\nDone. Database ML, schema projects, table fraud_ml_test_online is ready.")
