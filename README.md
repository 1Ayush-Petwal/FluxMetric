# FluxMetric- Advanced Predictive Analytics for Business Transformation

A dual-capability analytics system that predicts customer churn using supervised machine learning and forecasts future sales using time-series modelling, surfacing actionable insights through an interactive visualization layer.

**Tech Stack:** Python, XGBoost, Random Forest, Prophet / ARIMA, Pandas, Scikit-learn, Plotly Dash, MLflow, PostgreSQL

---

## Project Structure

```
predictive_analytics/
├── config/
│   └── config.yaml              # Feature lists, model hyperparameters, data paths
├── data/
│   ├── raw/                     # Original CRM and transactional data exports
│   └── processed/               # Feature-engineered, train/test split datasets
├── src/
│   ├── churn/
│   │   ├── feature_engineering.py # RFM scoring, behavioral and demographic features
│   │   ├── model.py               # XGBoost / Random Forest training and tuning
│   │   └── evaluator.py           # AUC-ROC, precision-recall, confusion matrix reporting
│   ├── forecasting/
│   │   ├── time_series.py         # Stationarity checks, decomposition, lag features
│   │   ├── model.py               # Prophet + ARIMA model fitting and selection
│   │   └── evaluator.py           # MAPE, RMSE, and forecast confidence intervals
│   ├── visualization/
│   │   └── dashboard.py           # Plotly Dash interactive dashboard for both models
│   └── utils/
│       └── helpers.py             # Config loader, MLflow run manager, shared utilities
├── models/                        # Saved model artifacts and experiment metadata
├── notebooks/                     # EDA, feature importance analysis, model comparisons
└── requirements.txt
```

## Modules Overview

| Module | Responsibility |
|--------|---------------|
| `churn/feature_engineering` | Constructs RFM metrics and behavioral signals from raw CRM data |
| `churn/model` | Trains, cross-validates, and serializes churn classification models |
| `churn/evaluator` | Generates classification reports and threshold analysis |
| `forecasting/time_series` | Preprocesses time-series data and engineers lag/rolling features |
| `forecasting/model` | Fits Prophet and ARIMA models with automatic parameter selection |
| `forecasting/evaluator` | Computes forecast accuracy metrics and residual diagnostics |
| `visualization/dashboard` | Renders interactive KPI dashboards and prediction drill-downs |
