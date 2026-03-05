"""
Evaluation utilities for the churn prediction model.
"""

from __future__ import annotations
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_curve,
)


class ChurnEvaluator:
    """Evaluates a trained ChurnModel on a held-out test set."""

    def __init__(self, model) -> None:
        self.model = model

    def compute_metrics(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Compute AUC-ROC, Average Precision, and a threshold-0.5 classification report."""
        probs = self.model.predict_proba(X_test)
        preds = (probs >= 0.5).astype(int)

        report = classification_report(y_test, preds, output_dict=True)
        return {
            "auc_roc": round(roc_auc_score(y_test, probs), 4),
            "avg_precision": round(average_precision_score(y_test, probs), 4),
            "f1": round(report["weighted avg"]["f1-score"], 4),
            "precision": round(report["weighted avg"]["precision"], 4),
            "recall": round(report["weighted avg"]["recall"], 4),
        }

    def threshold_analysis(
        self, X_test: pd.DataFrame, y_test: pd.Series, thresholds: List[float] | None = None
    ) -> pd.DataFrame:
        """Return precision / recall / F1 across decision thresholds."""
        thresholds = thresholds or list(np.arange(0.3, 0.8, 0.05))
        probs = self.model.predict_proba(X_test)
        rows = []
        for t in thresholds:
            preds = (probs >= t).astype(int)
            report = classification_report(y_test, preds, output_dict=True, zero_division=0)
            rows.append({
                "threshold": round(t, 2),
                "precision": round(report["1"]["precision"], 4),
                "recall": round(report["1"]["recall"], 4),
                "f1": round(report["1"]["f1-score"], 4),
            })
        return pd.DataFrame(rows)

    def feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """Return sorted feature importances from the underlying sklearn/XGB model."""
        clf = self.model._clf
        importances = getattr(clf, "feature_importances_", None)
        if importances is None:
            raise AttributeError("Underlying model does not expose feature_importances_.")
        return (
            pd.DataFrame({"feature": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def plot_roc_curve(self, X_test: pd.DataFrame, y_test: pd.Series, save_path: str | None = None) -> None:
        """Plot the ROC curve and annotate with AUC score."""
        probs = self.model.predict_proba(X_test)
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}", linewidth=2)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Churn Prediction — ROC Curve")
        ax.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()
