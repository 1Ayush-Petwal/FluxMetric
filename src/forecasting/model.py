"""
Unified forecasting model wrapper for Prophet and ARIMA/SARIMA.
"""

from __future__ import annotations
from pathlib import Path

import joblib
import pandas as pd


class ForecastModel:
    """Wrapper around Prophet and ARIMA providing a consistent fit/predict interface."""

    SUPPORTED_MODELS = ["prophet", "arima", "sarima"]

    def __init__(self, model_type: str = "prophet", params: dict | None = None) -> None:
        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(f"model_type must be one of {self.SUPPORTED_MODELS}")
        self.model_type = model_type
        self.params = params or {}
        self._model = None

    def fit(self, df: pd.DataFrame) -> None:
        """
        Fit the selected forecasting model.

        For Prophet: expects columns ['ds', 'y'].
        For ARIMA/SARIMA: expects a pd.Series with DatetimeIndex.
        """
        if self.model_type == "prophet":
            from prophet import Prophet
            prophet_params = {
                "seasonality_mode": self.params.get("seasonality_mode", "multiplicative"),
                "yearly_seasonality": self.params.get("yearly_seasonality", True),
                "weekly_seasonality": self.params.get("weekly_seasonality", True),
                "changepoint_prior_scale": self.params.get("changepoint_prior_scale", 0.05),
            }
            self._model = Prophet(**prophet_params)
            self._model.fit(df)

        elif self.model_type in ("arima", "sarima"):
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            order = tuple(self.params.get("order", (1, 1, 1)))
            seasonal_order = tuple(self.params.get("seasonal_order", (0, 0, 0, 0)))
            series = df if isinstance(df, pd.Series) else df.iloc[:, 0]
            self._model = SARIMAX(series, order=order, seasonal_order=seasonal_order).fit(disp=False)

    def predict(self, periods: int) -> pd.DataFrame:
        """Generate a forecast for the next `periods` steps."""
        if self.model_type == "prophet":
            future = self._model.make_future_dataframe(periods=periods, freq="W")
            forecast = self._model.predict(future)
            return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)

        else:
            forecast = self._model.get_forecast(steps=periods)
            summary = forecast.summary_frame(alpha=0.05)
            return pd.DataFrame({
                "ds": summary.index,
                "yhat": summary["mean"],
                "yhat_lower": summary["mean_ci_lower"],
                "yhat_upper": summary["mean_ci_upper"],
            }).reset_index(drop=True)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, path)

    def load(self, path: Path) -> None:
        self._model = joblib.load(path)
