"""Unit and FastAPI integration tests for Sales Forecasting System."""

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import app as app_module
from src.data_processing import (
    aggregate_weekly,
    clean_total_column,
    engineer_features,
    train_val_split,
)
from src.metrics import evaluate_model


class _StubARIMAModel:
    def forecast(self, steps: int):
        return np.log1p(np.full(steps, 1000.0))


def test_clean_and_aggregate_weekly():
    raw = pd.DataFrame(
        {
            "State": ["California"] * 3,
            "Date": ["2024-01-01", "2024-01-02", "2024-01-08"],
            "Total": ["$1,000.50", "500.50", "$2,000"],
        }
    )
    cleaned = clean_total_column(raw)
    assert cleaned["Total"].tolist() == [1000.5, 500.5, 2000.0]

    weekly = aggregate_weekly(cleaned)
    assert len(weekly) == 2
    assert weekly["State"].unique().tolist() == ["California"]


def test_feature_engineering_and_chronological_split():
    dates = pd.date_range("2024-01-01", periods=20, freq="W-MON")
    df = pd.DataFrame(
        {
            "State": ["Texas"] * 20,
            "Date": dates,
            "Total": np.linspace(10.0, 30.0, 20),
        }
    )
    featured = engineer_features(df)
    for col in ("lag_1", "lag_2", "lag_4", "lag_8", "rolling_mean_4", "rolling_std_4"):
        assert col in featured.columns
    assert not featured.isna().any().any()

    train_df, val_df = train_val_split(featured, val_weeks=4)
    assert len(val_df) == 4
    assert train_df["Date"].max() < val_df["Date"].min()


def test_evaluate_model_metrics():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    rmse, wape, bias, accuracy = evaluate_model(y_true, y_pred)
    assert np.isclose(wape, (20.0 / 600.0) * 100.0)
    assert np.isclose(bias, 0.0)
    assert np.isclose(accuracy, 100.0 - wape)
    assert rmse > 0


def test_api_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "MODELS_DIR", tmp_path)
    joblib.dump(
        {"model_name": "ARIMA", "model": _StubARIMAModel()},
        tmp_path / "California_best_model.pkl",
    )

    client = TestClient(app_module.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["trained_models_count"] == 1

    ui = client.get("/")
    assert ui.status_code == 200
    assert "<html" in ui.text.lower()

    forecast = client.get("/forecast/California?steps=4")
    assert forecast.status_code == 200
    body = forecast.json()
    assert body["model_used"] == "ARIMA"
    assert len(body["predictions"]) == 4
    assert np.allclose(body["predictions"], [1000.0] * 4)

    missing = client.get("/forecast/NonExistentState")
    assert missing.status_code == 404

    history = client.get("/history/California?weeks=4")
    assert history.status_code == 200
    assert len(history.json()["actuals"]) == 4
