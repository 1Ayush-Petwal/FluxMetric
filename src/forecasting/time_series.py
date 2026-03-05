"""
Time-series preprocessing and stationarity analysis.
"""

from __future__ import annotations
from typing import List, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import seasonal_decompose


class TimeSeriesProcessor:
    """Prepares raw sales data for forecasting model ingestion."""

    def __init__(self, date_col: str, target_col: str, freq: str = "W") -> None:
        self.date_col = date_col
        self.target_col = target_col
        self.freq = freq

    def resample(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse dates, set index, and resample to configured frequency."""
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df = df.set_index(self.date_col).sort_index()
        return df[[self.target_col]].resample(self.freq).sum().fillna(method="ffill")

    def stationarity_test(self, series: pd.Series) -> dict:
        """Run ADF and KPSS; return statistics and a composite stationarity verdict."""
        adf_stat, adf_p, *_ = adfuller(series.dropna())
        try:
            kpss_stat, kpss_p, *_ = kpss(series.dropna(), regression="c", nlags="auto")
        except Exception:
            kpss_p = None

        is_stationary = (adf_p < 0.05) and (kpss_p is None or kpss_p > 0.05)
        return {
            "adf_statistic": round(float(adf_stat), 4),
            "adf_pvalue": round(float(adf_p), 4),
            "kpss_pvalue": round(float(kpss_p), 4) if kpss_p is not None else None,
            "is_stationary": is_stationary,
        }

    def add_lag_features(self, df: pd.DataFrame, lags: List[int]) -> pd.DataFrame:
        """Add lag columns for the target variable (e.g., lag_1, lag_4, lag_52)."""
        df = df.copy()
        for lag in lags:
            df[f"lag_{lag}"] = df[self.target_col].shift(lag)
        return df.dropna()

    def add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add day-of-week, week-of-year, month, quarter, and year columns."""
        df = df.copy()
        idx = df.index
        df["dayofweek"] = idx.dayofweek
        df["weekofyear"] = idx.isocalendar().week.astype(int)
        df["month"] = idx.month
        df["quarter"] = idx.quarter
        df["year"] = idx.year
        return df

    def decompose(self, series: pd.Series, model: str = "additive", period: int = 52) -> Tuple:
        """
        Decompose a time series into trend, seasonal, and residual components.

        Returns:
            (trend: pd.Series, seasonal: pd.Series, residual: pd.Series)
        """
        result = seasonal_decompose(series.dropna(), model=model, period=period, extrapolate_trend="freq")
        return result.trend, result.seasonal, result.resid
