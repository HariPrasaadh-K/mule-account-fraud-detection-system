"""
generate_data.py
----------------
Generates a synthetic banking transaction dataset for mule account detection.

The dataset simulates:
  - Normal accounts: regular, low-frequency transactions
  - Mule accounts:   high-frequency, high-amount, concentrated receivers, night activity
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


# ── Helper: generate transactions for ONE account ────────────────────────────

def _generate_account_transactions(
    account_id: str,
    is_mule: bool,
    base_time: datetime,
) -> list[dict]:
    """
    Return a list of transaction dicts for a single account.

    Parameters
    ----------
    account_id : str  – unique account identifier
    is_mule    : bool – whether this account should exhibit mule-like behaviour
    base_time  : datetime – reference start time for transaction timestamps
    """

    if is_mule:
        # Mule behaviour: many transactions, large amounts, few receivers
        n_txns        = np.random.randint(40, 120)
        amount_mean   = np.random.uniform(3_000, 15_000)
        amount_std    = amount_mean * 0.4
        n_receivers   = np.random.randint(1, 4)          # concentrated receivers
        time_window_h = np.random.uniform(12, 72)        # bursts within short window
        night_bias    = 0.65                              # high night-time activity
    else:
        # Normal behaviour: few transactions, smaller amounts, many receivers
        n_txns        = np.random.randint(3, 25)
        amount_mean   = np.random.uniform(50, 800)
        amount_std    = amount_mean * 0.5
        n_receivers   = np.random.randint(3, 15)
        time_window_h = np.random.uniform(48, 720)       # spread over weeks
        night_bias    = 0.15                              # low night-time activity

    # Pool of receiver IDs available to this account
    receiver_pool = [f"RCV_{random.randint(1000, 9999)}" for _ in range(n_receivers)]

    transactions = []
    for _ in range(n_txns):
        # Decide whether this transaction falls at night (22:00–06:00)
        if random.random() < night_bias:
            hour = random.choice(list(range(22, 24)) + list(range(0, 6)))
        else:
            hour = random.randint(8, 21)

        offset_hours = random.uniform(0, time_window_h)
        txn_time     = base_time + timedelta(hours=offset_hours, minutes=random.randint(0, 59))
        txn_time     = txn_time.replace(hour=hour)

        amount = max(1.0, np.random.normal(amount_mean, amount_std))

        transactions.append({
            "account_id":         account_id,
            "transaction_amount": round(amount, 2),
            "timestamp":          txn_time.strftime("%Y-%m-%d %H:%M:%S"),
            "receiver_id":        random.choice(receiver_pool),
        })

    return transactions


# ── Public function ───────────────────────────────────────────────────────────

def generate_dataset(
    n_normal: int = 200,
    n_mule:   int = 40,
    output_path: str = "data/transactions.csv",
) -> pd.DataFrame:
    """
    Build and save a synthetic transaction dataset.

    Parameters
    ----------
    n_normal    : number of normal accounts to generate
    n_mule      : number of mule  accounts to generate
    output_path : where to write the CSV (relative to project root)

    Returns
    -------
    pd.DataFrame – the full transaction table
    """

    base_time  = datetime(2024, 1, 1, 8, 0, 0)
    all_rows   = []

    # ── Normal accounts ───────────────────────────────────────────────────────
    for i in range(n_normal):
        acct_id = f"ACCT_N_{i:04d}"
        rows    = _generate_account_transactions(acct_id, is_mule=False, base_time=base_time)
        all_rows.extend(rows)

    # ── Mule accounts ─────────────────────────────────────────────────────────
    for i in range(n_mule):
        acct_id = f"ACCT_M_{i:04d}"
        rows    = _generate_account_transactions(acct_id, is_mule=True,  base_time=base_time)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)  # shuffle rows

    df.to_csv(output_path, index=False)
    print(f"[generate_data] Dataset saved → {output_path}")
    print(f"[generate_data] Rows: {len(df):,}  |  Accounts: {df['account_id'].nunique()}")

    return df


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    generate_dataset()
