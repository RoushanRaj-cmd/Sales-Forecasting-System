# End-to-End Time Series Forecasting System

This repository contains a production-ready time series forecasting system designed to predict weekly sales volumes across 50 US states. 

It implements an automated pipeline that processes raw data, engineers chronological features, dynamically tunes hyperparamters, and trains five distinct models per state. The winning models are serialized and deployed via a FastAPI REST service.

## Models Implemented
* **Statistical**: ARIMA (via statsmodels)
* **Additive/Fourier**: Prophet (via Facebook Prophet)
* **Tree Ensembles**: XGBoost & LightGBM (with `RandomizedSearchCV` tuning)
* **Deep Learning**: LSTM (via PyTorch)

## Project Structure
```text
Sales Forecasting System /
|-- app.py                        # FastAPI application serving predictions
|-- requirements.txt              # Project dependencies
|-- saved_models/                 # Directory containing serialized best models (.pkl)
|   |-- model_performance_report.csv
|-- src/
    |-- data_processing.py        # Pipeline for cleaning, aggregating, and splitting
    |-- train.py                  # Orchestration script to train and evaluate models
    |-- models/                   # Individual model wrappers
```

## Setup Instructions

### 1. Environment Setup
It is highly recommended to run this project inside a Python Virtual Environment to prevent dependency conflicts.

```bash
# Create a virtual environment
python3 -m venv venv

# Activate the virtual environment (Linux/Mac)
source venv/bin/activate
# Or on Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Training the Models
Ensure the raw data file (`Forecasting Case- Study.xlsx - Sheet1.csv`) is present in the root directory.

Run the training script to process the data, train all 250 models (5 models x 50 states), perform Time-Series cross-validation, and export the winners to the `saved_models/` folder.

```bash
python src/train.py
```
*Note: Depending on your CPU, training may take 10-15 minutes as it performs RandomizedSearchCV hyperparameter tuning.*

After training completes, review the `saved_models/model_performance_report.csv` for detailed WAPE, RMSE, Bias, and Accuracy metrics.

### 3. Running the FastAPI Service
Once the models are saved, you can launch the API to serve 8-week forecasts dynamically.

```bash
uvicorn app:app --reload
```

### 4. Testing the API
You can test the API by opening another terminal and running a `curl` command for any state:

```bash
curl -X GET "http://127.0.0.1:8000/forecast/Texas"
```
Or simply open your browser and navigate to:
`http://127.0.0.1:8000/docs` to use the interactive Swagger UI.

## Methodologies
Please see the `documentation.pdf` for a highly detailed breakdown of the methodologies used, including:
* Target Logarithmic Scaling (`np.log1p`)
* Avoidance of Data Leakage (Strict `ffill()` and `TimeSeriesSplit`)
* Lag Feature definitions ($t-1$, $t-4$, $t-8$)
