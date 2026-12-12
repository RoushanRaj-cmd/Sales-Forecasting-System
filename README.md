# Sales Forecasting System

[![CI](https://github.com/RoushanRaj-cmd/Sales-Forecasting-System/actions/workflows/ci.yml/badge.svg)](https://github.com/RoushanRaj-cmd/Sales-Forecasting-System/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Multi-model time-series forecasting pipeline and FastAPI serving layer that benchmarks five distinct model families per US state on weekly sales data, selects the lowest-RMSE model per state, and serves 8-week forward projections and moving-average KPIs through an interactive browser dashboard.

---

## System Architecture

```mermaid
flowchart TB
    RAW["1. Raw Sales CSV<br/>data/sales_data.csv"] --> CLEAN["2. Currency Cleaning &<br/>Monday Weekly Resampling"]
    CLEAN --> FEAT["3. Feature Engineering<br/>log1p, Lags 1/2/4/8, Rolling 4w"]
    FEAT --> SPLIT["4. Chronological Split<br/>Last 8 Weeks Holdout"]

    subgraph TOURN["5. Per-State Model Tournament (43 States)"]
        M1["ARIMA"]
        M2["Prophet"]
        M3["XGBoost"]
        M4["LightGBM"]
        M5["PyTorch LSTM"]
    end

    SPLIT --> TOURN
    TOURN --> EVAL["6. Metric Evaluation<br/>RMSE, WAPE, Bias, Accuracy"]
    EVAL --> STORE["7. Artifact Store<br/>Best .pkl + CSV Report"]
    STORE --> API["8. FastAPI Server<br/>/forecast /history /metrics"]
    API --> UI["9. Interactive Dashboard<br/>frontend/index.html"]
```

---

## End-to-End Pipeline Walkthrough

### 1. Leakage-Safe Data Preprocessing (`src/data_processing.py`)
- **Normalization:** `clean_total_column()` strips currency symbols/commas and coerces targets to numeric floats.
- **Weekly Resampling (`W-MON`):** `aggregate_weekly()` distinguishes true zero-sales weeks from missing observation periods using weekly counts, then forward-fills (`ffill`) strictly forward in time so future observations never leak backward.
- **Variance Stabilization:** Applies `np.log1p(Total)` before training to compress orders-of-magnitude differences between high-volume states (e.g. California, Texas) and smaller markets; predictions are inverted cleanly via `np.expm1()` before metric computation and API responses.
- **Autoregressive Features:** Generates calendar indices (`month`, `weekofyear`), lags (`lag_1`, `lag_2`, `lag_4`, `lag_8`), and 1-step-shifted 4-week rolling mean/std (`rolling_mean_4`, `rolling_std_4`), dropping the initial 8 warm-up rows per state.

### 2. Per-State Model Tournament (`src/train.py` & `src/models/`)
- Holds out the final **8 weeks** per state chronologically (`train_val_split()`).
- Fits all 5 model families independently per state:
  - **Statistical:** ARIMA (`statsmodels`)
  - **Additive/Seasonal:** Facebook Prophet
  - **Gradient Boosted Trees:** XGBoost & LightGBM (tuned via `RandomizedSearchCV`)
  - **Sequence Deep Learning:** PyTorch LSTM operating over sliding recent history windows
- Computes business-scale `RMSE`, `WAPE (%)`, `Forecast Bias (%)`, and `Forecast Accuracy (%) = max(0, 100 - WAPE)` in `src/metrics.py`, serializes the lowest-RMSE model plus its inference state (`last_train_row`, `recent_history`, `last_date`) to `saved_models/<State>_best_model.pkl`, and writes the full benchmark table to `saved_models/model_performance_report.csv`.

### 3. FastAPI Inference & Dashboard (`app.py`, `frontend/index.html`)
- Caches aggregated historical actuals in memory via `@lru_cache(maxsize=1)`.
- Dispatches recursive multi-step forecasting according to the winning model's artifact interface (`Prophet`, `XGBoost`/`LightGBM`, `LSTM`, or `ARIMA`).
- Serves the interactive Chart.js dashboard at `GET /` with historical actuals vs. 8-week projections and dynamic KPI cards.

---

## Verified Benchmarks (43 US States, 8-Week Holdout)

Computed directly from [`saved_models/model_performance_report.csv`](saved_models/model_performance_report.csv):

| Model Family | Mean Forecast Accuracy (`100 - WAPE`) | Mean WAPE (%) | Per-State Lowest-RMSE Wins |
|---|---:|---:|---:|
| PyTorch LSTM | **88.03%** | **11.97%** | 0 |
| ARIMA (`statsmodels`) | 83.59% | 16.41% | 18 |
| XGBoost (`RandomizedSearchCV`) | 79.38% | 20.62% | **22** |
| LightGBM | 75.73% | 24.27% | 3 |
| Prophet | 68.31% | 31.69% | 0 |

*Individual state models achieve up to **89.6%** accuracy. Winner selection optimizes RMSE, which penalizes peak-week outliers more strongly than WAPE.*

---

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

# Train targeted states quickly (or omit --state to train all 43 states)
python -m src.train --state California Texas

# Start FastAPI server & dashboard
uvicorn app:app --reload --port 8000
```

Open `http://localhost:8000` for the dashboard or `http://localhost:8000/docs` for Swagger UI.

### Docker

```bash
docker compose up --build
```

## API Reference

| Endpoint | Description |
|---|---|
| `GET /` | Interactive forecasting dashboard |
| `GET /forecast/{state}?steps=8` | N-week sales forecast using the state's serialized winner (`steps` 1–52) |
| `GET /history/{state}?weeks=8` | Recent aggregated weekly historical actuals (`weeks` 1–260) |
| `GET /states` | List of all states available in `data/sales_data.csv` |
| `GET /metrics` | Aggregated model-family benchmark metrics |
| `GET /health` | Readiness status and count of trained model artifacts |

## Testing & Linting

```bash
ruff check app.py src/data_processing.py src/metrics.py src/train.py tests
pytest -v
```
