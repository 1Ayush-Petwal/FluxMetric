"""
Shared utilities for the predictive analytics project.
"""

from __future__ import annotations
import logging
import yaml
import mlflow
from pathlib import Path
from typing import Any, Dict


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a configured logger."""
    logging.basicConfig(format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger


def start_mlflow_run(experiment_name: str, run_name: str) -> mlflow.ActiveRun:
    """Create or resume an MLflow experiment and start a named run."""
    mlflow.set_experiment(experiment_name)
    return mlflow.start_run(run_name=run_name)
