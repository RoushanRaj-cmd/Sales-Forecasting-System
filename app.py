from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import joblib
import os
import sys
import numpy as np
from pydantic import BaseModel
from typing import List

# CRITICAL FIX: Add 'src' to path and import models so joblib can load the .pkl files
sys.path.append(os.path.abspath("src"))
from models.arima_model import ARIMAModel
from models.prophet_model import ProphetModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel
from models.lightgbm_model import LightGBMModel
import pandas as pd
from functools import lru_cache
from src.data_processing import clean_total_column, aggregate_weekly

app = FastAPI(title="State Sales Forecasting API")

class ForecastResponse(BaseModel):
    state: str
    model_used: str
    forecast_steps: int
    predictions: List[float]

@app.get("/", response_class=HTMLResponse)
async def get_ui():
    try:
        with open("index.html", "r") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>Error: index.html not found!</h1>"

@app.get("/forecast/{state}", response_model=ForecastResponse)
def get_forecast(state: str, steps: int = 8):
    try:
        model_filename = state.replace(" ", "_")
        model_path = f"saved_models/{model_filename}_best_model.pkl"
        if not os.path.exists(model_path):
            raise HTTPException(status_code=404, detail=f"Model for state '{state}' not found.")
            
        artifact = joblib.load(model_path)
        model = artifact['model']
        model_name = artifact['model_name']
        
        if model_name == 'Prophet':
            preds = model.forecast(steps, artifact['last_date'])
        elif model_name in ['XGBoost', 'LightGBM']:
            preds = model.forecast(steps, artifact['last_train_row'])
        elif model_name == 'LSTM':
            preds = model.forecast(steps, artifact['recent_history'])
        else: # ARIMA
            preds = model.forecast(steps)
            
        # Reverse the log transformation before sending to user
        preds_actual = np.expm1(preds)
            
        return {
            "state": state,
            "model_used": model_name,
            "forecast_steps": steps,
            "predictions": preds_actual.tolist()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating forecast: {str(e)}")

@lru_cache(maxsize=1)
def get_historical_data():
    df = pd.read_csv("Forecasting Case- Study.xlsx - Sheet1.csv")
    df = clean_total_column(df)
    df = aggregate_weekly(df)
    return df

@app.get("/history/{state}")
def get_history(state: str, weeks: int = 8):
    try:
        df = get_historical_data()
        state_df = df[df['State'] == state].tail(weeks)
        if state_df.empty:
            raise HTTPException(status_code=404, detail=f"No history found for state '{state}'")
            
        return {
            "state": state,
            "dates": state_df['Date'].dt.strftime('%Y-%m-%d').tolist(),
            "actuals": state_df['Total'].tolist()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching history: {str(e)}")

