"""
Churn prediction model: XGBoost and Random Forest with cross-validated tuning.
"""

from __future__ import annotations
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


class ChurnModel:
    """Trains and manages churn classification models with MLflow experiment tracking."""

    SUPPORTED_ALGORITHMS = ["xgboost", "random_forest"]

    _DEFAULTS = {
        "xgboost": {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": 3,
            "eval_metric": "auc",
            "use_label_encoder": False,
            "random_state": 42,
        },
        "random_forest": {
            "n_estimators": 300,
            "max_depth": 10,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
        },
    }

    def __init__(self, algorithm: str = "xgboost", hyperparams: dict | None = None) -> None:
        if algorithm not in self.SUPPORTED_ALGORITHMS:
            raise ValueError(f"algorithm must be one of {self.SUPPORTED_ALGORITHMS}")
        self.algorithm = algorithm
        params = {**self._DEFAULTS[algorithm], **(hyperparams or {})}

        if algorithm == "xgboost":
            self._clf = XGBClassifier(**params)
        else:
            self._clf = RandomForestClassifier(**params)

    def train(self, X_train: pd.DataFrame, y_train: pd.Series, cv_folds: int = 5) -> dict:
        """
        Fit the model and log cross-validated AUC to MLflow.

        Returns:
            {"mean_cv_auc": float, "std_cv_auc": float}
        """
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self._clf, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

        self._clf.fit(X_train, y_train)

        with mlflow.start_run(nested=True):
            mlflow.log_param("algorithm", self.algorithm)
            mlflow.log_metric("cv_auc_mean", float(cv_scores.mean()))
            mlflow.log_metric("cv_auc_std", float(cv_scores.std()))

        return {"mean_cv_auc": float(cv_scores.mean()), "std_cv_auc": float(cv_scores.std())}

    def predict_proba(self, X: pd.DataFrame) -> pd.Series:
        """Return churn probability for the positive class."""
        return pd.Series(self._clf.predict_proba(X)[:, 1], index=X.index)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._clf, path)

    def load(self, path: Path) -> None:
        self._clf = joblib.load(path)
