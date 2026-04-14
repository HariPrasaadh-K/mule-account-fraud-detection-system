"""
utils/features.py
-----------------
Transforms raw transaction records into per-account behavioural features
that the anomaly-detection model can consume.

Feature dictionary
──────────────────
total_transactions   – how many transactions the account made
total_amount         – sum of all transaction amounts
avg_amount           – mean transaction amount
max_amount           – largest single transaction
std_amount           – spread / volatility of amounts
unique_receivers     – number of distinct recipients
receiver_concentration – (1 / unique_receivers) × total_transactions
                         high value ⟹ money funnelled to very few accounts
time_span_hours      – hours between first and last transaction
txn_per_hour         – transaction rate (velocity)
night_txn_ratio      – fraction of transactions between 22:00 and 06:00
"""

import pandas as pd
import numpy as np


# ── Internal helpers ──────────────────────────────────────────────────────────

def _is_night_hour(hour: int) -> bool:
    """Return True if `hour` falls in the 22:00–06:00 window."""
    return hour >= 22 or hour < 6


# ── Public API ────────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and type-cast the raw transaction DataFrame.

    Steps
    -----
    1. Parse `timestamp` column to datetime (coerce bad values → NaT).
    2. Drop rows where timestamp or transaction_amount is missing.
    3. Ensure transaction_amount is numeric and non-negative.

    Parameters
    ----------
    df : raw DataFrame from uploaded CSV

    Returns
    -------
    Cleaned DataFrame
    """
    df = df.copy()

    # 1. Parse timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # 2. Drop rows with unparseable timestamps or missing amounts
    before = len(df)
    df.dropna(subset=["timestamp", "transaction_amount"], inplace=True)
    dropped = before - len(df)
    if dropped:
        print(f"[features] Dropped {dropped} rows with missing/invalid values.")

    # 3. Coerce amounts to float; remove non-positive values
    df["transaction_amount"] = pd.to_numeric(df["transaction_amount"], errors="coerce")
    df = df[df["transaction_amount"] > 0]

    # 4. Derive hour column for night-ratio calculation
    df["hour"] = df["timestamp"].dt.hour

    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction rows into one feature vector per account.

    Parameters
    ----------
    df : cleaned DataFrame produced by `preprocess()`

    Returns
    -------
    DataFrame indexed by account_id with one row per account
    """

    def _account_features(group: pd.DataFrame) -> pd.Series:
        amounts   = group["transaction_amount"]
        receivers = group["receiver_id"]
        timestamps = group["timestamp"]
        hours      = group["hour"]

        total_txns    = len(group)
        total_amount  = amounts.sum()
        avg_amount    = amounts.mean()
        max_amount    = amounts.max()
        # Use ddof=0 so single-transaction accounts don't produce NaN
        std_amount    = amounts.std(ddof=0) if total_txns > 1 else 0.0

        unique_rcv    = receivers.nunique()

        # Receiver concentration: higher ⟹ fewer distinct receivers per transaction
        # Formula: total_txns / unique_receivers  (normalised later by scaler)
        rcv_concentration = total_txns / unique_rcv if unique_rcv > 0 else total_txns

        # Time span between first and last transaction (in hours)
        time_span_h = (timestamps.max() - timestamps.min()).total_seconds() / 3600
        time_span_h = max(time_span_h, 1e-6)   # avoid division by zero

        # Transaction velocity
        txn_per_hour = total_txns / time_span_h

        # Night activity ratio
        night_count     = hours.apply(_is_night_hour).sum()
        night_txn_ratio = night_count / total_txns

        return pd.Series({
            "total_transactions":    total_txns,
            "total_amount":          round(total_amount, 2),
            "avg_amount":            round(avg_amount, 2),
            "max_amount":            round(max_amount, 2),
            "std_amount":            round(std_amount, 2),
            "unique_receivers":      unique_rcv,
            "receiver_concentration": round(rcv_concentration, 4),
            "time_span_hours":       round(time_span_h, 4),
            "txn_per_hour":          round(txn_per_hour, 6),
            "night_txn_ratio":       round(night_txn_ratio, 4),
        })

    features_df = (
        df.groupby("account_id")
          .apply(_account_features)
          .reset_index()
    )

    print(f"[features] Feature matrix shape: {features_df.shape}")
    return features_df


FEATURE_COLUMNS = [
    "total_transactions",
    "total_amount",
    "avg_amount",
    "max_amount",
    "std_amount",
    "unique_receivers",
    "receiver_concentration",
    "time_span_hours",
    "txn_per_hour",
    "night_txn_ratio",
]
