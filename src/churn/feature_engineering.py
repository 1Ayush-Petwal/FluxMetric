"""
Feature engineering for customer churn prediction.
"""

from __future__ import annotations
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


class ChurnFeatureEngineer:
    """Transforms raw CRM data into a feature matrix for churn classification."""

    def __init__(self, config: dict) -> None:
        self.config = config
        self.scaler = StandardScaler()
        self._label_encoders: dict = {}
        self._fitted = False

    def compute_rfm(self, df: pd.DataFrame, snapshot_date: str) -> pd.DataFrame:
        """Calculate Recency, Frequency, and Monetary scores per customer."""
        snap = pd.Timestamp(snapshot_date)
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])

        rfm = df.groupby("customer_id").agg(
            recency=("date", lambda x: (snap - x.max()).days),
            frequency=("date", "count"),
            monetary=("amount", "sum"),
        ).reset_index()

        # Quintile scoring 1–5
        for col in ["recency", "frequency", "monetary"]:
            ascending = col == "recency"  # lower recency = better
            rfm[f"{col}_score"] = pd.qcut(
                rfm[col], q=5, labels=[5, 4, 3, 2, 1] if ascending else [1, 2, 3, 4, 5],
                duplicates="drop",
            ).astype(int)
        rfm["rfm_score"] = rfm["recency_score"] + rfm["frequency_score"] + rfm["monetary_score"]
        return rfm

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        cat_cols = [c for c in df.columns if df[c].dtype == "object"]
        for col in cat_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self._label_encoders[col] = le
            else:
                le = self._label_encoders.get(col)
                if le:
                    df[col] = le.transform(df[col].astype(str))
        return df

    def build_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Run the full feature engineering pipeline."""
        df = df.copy()
        df = df.fillna(df.median(numeric_only=True))
        df = self._encode_categoricals(df, fit=fit)

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target = self.config.get("target_col", "churned")
        feature_cols = [c for c in numeric_cols if c != target]

        if fit:
            df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
            self._fitted = True
        else:
            df[feature_cols] = self.scaler.transform(df[feature_cols])
        return df

    def split(
        self, df: pd.DataFrame, target_col: str, test_size: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Stratified train/test split preserving churn class ratio."""
        feature_cols = [c for c in df.columns if c != target_col]
        X = df[feature_cols]
        y = df[target_col]
        return train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
