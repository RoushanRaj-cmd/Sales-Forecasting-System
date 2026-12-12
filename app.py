"""FastAPI inference server and dashboard host for state-level sales forecasting."""

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# Ensure pickled model modules under `src/models` resolve during joblib.load
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.data_processing import aggregate_weekly, clean_total_column  # noqa: E402

DATA_PATH = Path(os.getenv("SALES_DATA_PATH", "data/sales_data.csv"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", "saved_models"))
FRONTEND_HTML = Path("frontend/index.html")

app = FastAPI(
    title="State Sales Forecasting API",
    description="Multi-model weekly sales forecasting service across US states.",
    version="1.0.0",
)


class ForecastResponse(BaseModel):
    state: str
    model_used: str
    forecast_steps: int
    predictions: List[float]


class HistoryResponse(BaseModel):
    state: str
    dates: List[str]
    actuals: List[float]


@lru_cache(maxsize=1)
def get_historical_data() -> pd.DataFrame:
    """Load, clean, and aggregate weekly historical sales once per process."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Sales dataset not found at '{DATA_PATH}'")
    df = pd.read_csv(DATA_PATH)
    df = clean_total_column(df)
    return aggregate_weekly(df)


@app.get("/health")
def health_check():
    """Return service status and count of trained model artifacts available."""
    trained_models = sorted(
        p.stem.replace("_best_model", "") for p in MODELS_DIR.glob("*_best_model.pkl")
    )
    return {
        "status": "ok",
        "dataset_available": DATA_PATH.exists(),
        "trained_models_count": len(trained_models),
    }


@app.get("/states")
def list_states():
    """List states available in the historical dataset and their model availability."""
    df = get_historical_data()
    states = sorted(df["State"].dropna().unique().tolist())
    return {"count": len(states), "states": states}


@app.get("/metrics")
def get_benchmark_metrics():
    """Serve verified model evaluation metrics from saved_models/model_performance_report.csv."""
    report_path = MODELS_DIR / "model_performance_report.csv"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark report not found.")
    report_df = pd.read_csv(report_path)
    summary = (
        report_df.groupby("Model")[["WAPE (%)", "Forecast Accuracy (%)"]]
        .mean()
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )
    return {"states_evaluated": int(report_df["State"].nunique()), "model_summary": summary}


@app.get("/", response_class=HTMLResponse)
async def get_ui():
    """Serve the interactive forecast visualization dashboard."""
    if not FRONTEND_HTML.exists():
        raise HTTPException(status_code=404, detail="Dashboard HTML not found.")
    return FRONTEND_HTML.read_text(encoding="utf-8")


@app.get("/forecast/{state}", response_model=ForecastResponse)
def get_forecast(state: str, steps: int = Query(default=8, ge=1, le=52)):
    """Generate an N-week sales forecast using the winning serialized model for a state."""
    safe_state = os.path.basename(state).replace(" ", "_")
    model_path = MODELS_DIR / f"{safe_state}_best_model.pkl"
    if not model_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Trained model for '{state}' not found. "
                f'Run `python -m src.train --state "{state}"` to generate it.'
            ),
        )

    try:
        artifact = joblib.load(model_path)
        model = artifact["model"]
        model_name = artifact["model_name"]

        if model_name == "Prophet":
            preds = model.forecast(steps, artifact["last_date"])
        elif model_name in ("XGBoost", "LightGBM"):
            preds = model.forecast(steps, artifact["last_train_row"])
        elif model_name == "LSTM":
            preds = model.forecast(steps, artifact["recent_history"])
        else:
            preds = model.forecast(steps)

        preds_actual = np.expm1(preds)
        return {
            "state": state,
            "model_used": model_name,
            "forecast_steps": steps,
            "predictions": np.asarray(preds_actual, dtype=float).tolist(),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error generating forecast: {exc}") from exc


@app.get("/history/{state}", response_model=HistoryResponse)
def get_history(state: str, weeks: int = Query(default=8, ge=1, le=260)):
    """Return the most recent `weeks` of aggregated weekly actuals for a state."""
    try:
        df = get_historical_data()
        state_df = df[df["State"] == state].tail(weeks)
        if state_df.empty:
            raise HTTPException(status_code=404, detail=f"No history found for state '{state}'.")

        return {
            "state": state,
            "dates": state_df["Date"].dt.strftime("%Y-%m-%d").tolist(),
            "actuals": state_df["Total"].astype(float).tolist(),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error fetching history: {exc}") from exc
