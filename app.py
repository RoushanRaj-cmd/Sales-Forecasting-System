from fastapi import FastAPI, HTTPException
import joblib
import os
import sys
import numpy as np
from pydantic import BaseModel
from typing import List

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
app = FastAPI(
    title="Time Series Forecasting API",
    description="API to serve predictions from the trained forecasting models for each state.",
    version="1.0.0"
)

class ForecastResponse(BaseModel):
    state: str
    model_used: str
    forecast_steps: int
    predictions: List[float]

@app.get("/")
def read_root():
    return {"message": "Welcome to the Forecasting API. Use /docs to see endpoints."}

@app.get("/forecast/{state}", response_model=ForecastResponse)
def get_forecast(state: str, steps: int = 8):
    """
    Get forecast for the specified state for the next `steps` weeks.
    """
    model_path = f"saved_models/{state.replace(' ', '_')}_best_model.pkl"
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail=f"Model for state '{state}' not found.")
        
    artifact = joblib.load(model_path)
    model = artifact['model']
    model_name = artifact['model_name']
    
    try:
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
