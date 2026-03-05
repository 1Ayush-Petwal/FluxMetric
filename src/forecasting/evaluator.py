"""
Forecast evaluation: accuracy metrics, residual diagnostics, and model comparison.
"""

from __future__ import annotations
from typing import Dict, List

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox


class ForecastEvaluator:
    """Evaluates and compares trained ForecastModel instances."""

    def compute_metrics(self, y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
        """Compute MAPE, RMSE, and MAE on a held-out window."""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        mask = y_true != 0
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))) * 100
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        mae = float(np.mean(np.abs(y_true - y_pred)))
        return {"mape": round(mape, 4), "rmse": round(rmse, 4), "mae": round(mae, 4)}

    def residual_diagnostics(self, y_true: pd.Series, y_pred: pd.Series) -> Dict:
        """Run Ljung-Box test on residuals for autocorrelation."""
        residuals = pd.Series(np.array(y_true) - np.array(y_pred))
        lb = acorr_ljungbox(residuals, lags=[10], return_df=True)
        return {
            "mean_residual": round(float(residuals.mean()), 4),
            "std_residual": round(float(residuals.std()), 4),
            "ljungbox_statistic": round(float(lb["lb_stat"].iloc[0]), 4),
            "ljungbox_pvalue": round(float(lb["lb_pvalue"].iloc[0]), 4),
            "no_autocorrelation": bool(lb["lb_pvalue"].iloc[0] > 0.05),
        }

    def compare_models(self, results: List[Dict]) -> pd.DataFrame:
        """Rank multiple model result dicts by MAPE ascending."""
        return (
            pd.DataFrame(results)
            .sort_values("mape", ascending=True)
            .reset_index(drop=True)
            .assign(rank=lambda df: df.index + 1)
        )
