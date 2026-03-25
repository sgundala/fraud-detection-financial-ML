"""Database access layer for training and real-time inference."""

import pandas as pd
import psycopg2
from psycopg2 import pool

from config import DB_CONFIG, DB_TABLE

_pool: pool.SimpleConnectionPool | None = None


def get_pool() -> pool.SimpleConnectionPool:
    global _pool
    if _pool is None or _pool.closed:
        _pool = pool.SimpleConnectionPool(minconn=2, maxconn=10, **DB_CONFIG)
    return _pool


def load_training_data() -> pd.DataFrame:
    """Load the full table for training."""
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        df = pd.read_sql(f"SELECT * FROM {DB_TABLE}", conn)
    finally:
        conn.close()
    return df


def get_customer_history(customer_id: str) -> pd.DataFrame:
    """Fetch a customer's past transactions for real-time aggregate computation."""
    p = get_pool()
    conn = p.getconn()
    try:
        df = pd.read_sql(
            f"SELECT amount, country, merchant_category, transaction_time "
            f"FROM {DB_TABLE} WHERE customer_id = %s "
            f"ORDER BY transaction_time DESC LIMIT 100",
            conn,
            params=(customer_id,),
        )
    finally:
        p.putconn(conn)
    return df


def ensure_customer_index():
    """Create an index on customer_id for fast lookups."""
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = True
    try:
        cur = conn.cursor()
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS idx_customer_id "
            f"ON {DB_TABLE} (customer_id);"
        )
        cur.close()
    finally:
        conn.close()
