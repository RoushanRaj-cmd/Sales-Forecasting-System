# Sales Forecasting System

[![CI](https://github.com/RoushanRaj-cmd/Sales-Forecasting-System/actions/workflows/ci.yml/badge.svg)](https://github.com/RoushanRaj-cmd/Sales-Forecasting-System/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Multi-model time-series forecasting pipeline and FastAPI serving layer that benchmarks five forecasting families per US state on weekly sales data, selects the lowest-RMSE winner per state, and serves interactive 8-week projections through a web dashboard.

## Architecture

```mermaid
flowchart LR
    RAW["data/sales_data.csv\nState-Level Sales"] --> PREP["Weekly Resampling (W-MON)\nlog1p + Lags + Rolling Stats"]
    PREP --> SPLIT["Chronological Split\n(Last 8 Weeks Holdout)"]
    SPLIT --> TOURN["Per-State Model Tournament\nARIMA · Prophet · XGBoost · LightGBM · LSTM"]
    TOURN --> EVAL["RMSE / WAPE / Bias Selection"]
    EVAL --> STORE["saved_models/\nBest Artifact + CSV Report"]
    STORE --> API["FastAPI Service\n/forecast · /history · /metrics · /health"]
    API --> UI["frontend/index.html\nInteractive Chart & KPI Cards"]
```

## Verified Benchmarks (43 US States, 8-Week Holdout)

Aggregated directly from [`saved_models/model_performance_report.csv`](saved_models/model_performance_report.csv):

| Model Family | Mean Forecast Accuracy (`100 - WAPE`) | Mean WAPE (%) | Per-State Lowest-RMSE Wins |
|---|---:|---:|---:|
| PyTorch LSTM | **88.03%** | **11.97%** | 0 |
| ARIMA (`statsmodels`) | 83.59% | 16.41% | 18 |
| XGBoost (`RandomizedSearchCV`) | 79.38% | 20.62% | **22** |
| LightGBM | 75.73% | 24.27% | 3 |
| Prophet | 68.31% | 31.69% | 0 |

*Note: Individual state models achieve up to **89.6%** accuracy. Winner selection optimizes RMSE, which penalizes peak-week outliers more heavily than WAPE.*

## Project Structure

```text
.
├── app.py                         # FastAPI server (/forecast, /history, /metrics, /states, /health)
├── data/
│   └── sales_data.csv             # Historical state-level sales dataset
├── frontend/
│   └── index.html                 # Interactive chart & KPI dashboard
├── saved_models/
│   └── model_performance_report.csv
├── src/
│   ├── data_processing.py         # Cleaning, weekly resampling, lag/rolling features
│   ├── metrics.py                 # RMSE, WAPE, Bias, Accuracy evaluators
│   ├── train.py                   # CLI training & per-state model selection
│   └── models/                    # ARIMA, Prophet, XGBoost, LightGBM, LSTM wrappers
├── tests/                         # Unit + FastAPI TestClient integration tests
├── Dockerfile
└── docker-compose.yml
```

## Quickstart

### Local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train models (all 43 states, or pass --state for fast targeted runs)
python -m src.train --state California Texas

# Start API & dashboard
uvicorn app:app --reload --port 8000
```

Open `http://localhost:8000` for the dashboard, or `http://localhost:8000/docs` for Swagger UI.

### Docker

```bash
docker compose up --build
```

## API Reference

- `GET /` — Interactive forecasting dashboard
- `GET /forecast/{state}?steps=8` — N-week forecast using the state's winning model
- `GET /history/{state}?weeks=8` — Recent weekly historical actuals
- `GET /states` — Available states in the dataset
- `GET /metrics` — Verified model-family benchmark summary
- `GET /health` — Service readiness and loaded model count

## Testing & Linting

```bash
ruff check app.py src/data_processing.py src/metrics.py src/train.py tests
pytest -v
```
