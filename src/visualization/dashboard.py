"""
Plotly Dash interactive analytics dashboard.

Tabs:
  1. Churn Analysis  — feature importance, ROC curve, threshold slider, prediction table
  2. Sales Forecast  — historical + predicted line chart, confidence bands, MAPE KPI card
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, dash_table
import plotly.express as px


class Dashboard:
    """Builds and serves the Plotly Dash analytics dashboard."""

    def __init__(self, churn_model, forecast_model, port: int = 8050) -> None:
        self.churn_model = churn_model
        self.forecast_model = forecast_model
        self.port = port
        self.app = Dash(__name__, title="Predictive Analytics Dashboard")
        self.build_layout()
        self.register_callbacks()

    def build_layout(self) -> None:
        self.app.layout = html.Div([
            html.H1("Predictive Analytics Dashboard", style={"textAlign": "center", "fontFamily": "Inter, sans-serif"}),
            dcc.Tabs(id="tabs", value="churn", children=[
                dcc.Tab(label="Churn Analysis", value="churn"),
                dcc.Tab(label="Sales Forecast", value="forecast"),
            ]),
            html.Div(id="tab-content", style={"padding": "20px"}),
        ])

    def register_callbacks(self) -> None:
        @self.app.callback(
            Output("tab-content", "children"),
            Input("tabs", "value"),
        )
        def render_tab(tab: str):
            if tab == "churn":
                return self._churn_layout()
            return self._forecast_layout()

    def _churn_layout(self) -> html.Div:
        return html.Div([
            html.H3("Feature Importance"),
            dcc.Graph(id="feature-importance-chart"),
            html.H3("ROC Curve"),
            dcc.Graph(id="roc-curve"),
            html.H3("Decision Threshold Analysis"),
            dcc.Slider(id="threshold-slider", min=0.1, max=0.9, step=0.05, value=0.5,
                       marks={i / 10: str(i / 10) for i in range(1, 10)}),
            dash_table.DataTable(id="threshold-table"),
        ])

    def _forecast_layout(self) -> html.Div:
        return html.Div([
            html.H3("Sales Forecast"),
            dcc.Graph(id="forecast-chart"),
            html.Div(id="mape-kpi", style={"fontSize": "1.5rem", "marginTop": "10px"}),
        ])

    def run(self, debug: bool = False) -> None:
        self.app.run(debug=debug, port=self.port)
