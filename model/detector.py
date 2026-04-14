"""
model/detector.py
-----------------
Encapsulates the full ML pipeline for mule-account detection:

  1. Scale features with MinMaxScaler (values → [0, 1])
  2. Fit an Isolation Forest to detect anomalous (mule-like) accounts
  3. Convert raw anomaly scores to a 0–100 risk score
  4. Assign human-readable risk labels

Why Isolation Forest?
─────────────────────
Isolation Forest is an unsupervised anomaly-detection algorithm that works
by randomly partitioning features.  Anomalous points (mule accounts) are
easier to isolate — they require fewer random cuts — and therefore receive
a lower "average path length" score, which maps to a high anomaly score.

No labelled fraud data is required, making it ideal for this problem.

Model hyperparameters
─────────────────────
n_estimators  = 200  – number of isolation trees (more → more stable scores)
contamination = 0.15 – estimated fraction of outliers in the data (15 %)
random_state  = 42   – ensures reproducible results
max_samples   = 'auto' – uses min(256, n_samples) per tree
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

from utils.features import FEATURE_COLUMNS


# ── Risk-label thresholds ──────────────────────────────────────────────────────
RISK_THRESHOLDS = {
    "High Risk":   (70, 100),
    "Medium Risk": (40, 69),
    "Low Risk":    (0,  39),
}


def _label_risk(score: float) -> str:
    """Map a numeric risk score (0–100) to a human-readable label."""
    if score >= 70:
        return "High Risk"
    elif score >= 40:
        return "Medium Risk"
    return "Low Risk"


class MuleDetector:
    """
    End-to-end mule-account detection pipeline.

    Usage
    -----
    detector = MuleDetector()
    results  = detector.fit_predict(features_df)
    """

    def __init__(
        self,
        n_estimators: int  = 200,
        contamination: float = 0.15,
        random_state: int  = 42,
    ):
        self.scaler = MinMaxScaler()
        self.model  = IsolationForest(
            n_estimators  = n_estimators,
            contamination = contamination,
            random_state  = random_state,
            max_samples   = "auto",
            n_jobs        = -1,   # use all CPU cores
        )

    # ── Step 1: Scale ─────────────────────────────────────────────────────────
    def _scale(self, features_df: pd.DataFrame) -> np.ndarray:
        """Normalise feature columns to [0, 1] using MinMaxScaler."""
        X = features_df[FEATURE_COLUMNS].values
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled

    # ── Step 2: Fit + Score ───────────────────────────────────────────────────
    def _fit_score(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Fit the Isolation Forest and return decision scores.

        `decision_function` returns scores where:
          - More negative  ⟹ more anomalous (higher mule likelihood)
          - More positive  ⟹ more normal

        We invert and normalise to get a 0–100 risk score.
        """
        self.model.fit(X_scaled)
        raw_scores = self.model.decision_function(X_scaled)
        return raw_scores

    # ── Step 3: Convert to risk score ─────────────────────────────────────────
    @staticmethod
    def _to_risk_score(raw_scores: np.ndarray) -> np.ndarray:
        """
        Transform Isolation Forest decision scores to a 0–100 risk scale.

        Process
        -------
        1. Invert scores so higher ⟹ more suspicious.
        2. Normalise to [0, 1] using observed min/max.
        3. Scale to [0, 100] and round to integers.
        """
        inverted   = -raw_scores                              # flip: higher = more anomalous
        min_val    = inverted.min()
        max_val    = inverted.max()
        normalised = (inverted - min_val) / (max_val - min_val + 1e-9)
        risk_scores = (normalised * 100).round().astype(int)
        return risk_scores

    # ── Public API ─────────────────────────────────────────────────────────────
    def fit_predict(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the full detection pipeline on a feature DataFrame.

        Parameters
        ----------
        features_df : output of `engineer_features()` — one row per account

        Returns
        -------
        DataFrame with columns:
            account_id, <feature columns>, risk_score, risk_label
        Sorted descending by risk_score.
        """
        print("[detector] Scaling features …")
        X_scaled    = self._scale(features_df)

        print("[detector] Training Isolation Forest …")
        raw_scores  = self._fit_score(X_scaled)

        print("[detector] Computing risk scores …")
        risk_scores = self._to_risk_score(raw_scores)
        risk_labels = [_label_risk(s) for s in risk_scores]

        results = features_df.copy()
        results["risk_score"] = risk_scores
        results["risk_label"] = risk_labels

        # Sort: highest risk first
        results.sort_values("risk_score", ascending=False, inplace=True)
        results.reset_index(drop=True, inplace=True)

        # Summary log
        label_counts = results["risk_label"].value_counts()
        print("[detector] Results:")
        for label, count in label_counts.items():
            print(f"           {label}: {count} accounts")

        return results
