import pandas as pd
import numpy as np
import os
import joblib
import warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error
from data_processing import process_data, train_val_split

warnings.filterwarnings('ignore')

from models.arima_model import ARIMAModel
from models.prophet_model import ProphetModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel
from models.lightgbm_model import LightGBMModel

def evaluate_model(y_true, y_pred):
    epsilon = 1e-8
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))    
    wape = (np.sum(np.abs(y_true - y_pred)) / (np.sum(y_true) + epsilon)) * 100    
    bias = (np.sum(y_pred - y_true) / (np.sum(y_true) + epsilon)) * 100    
    accuracy = max(0, 100 - wape)
    return rmse, wape, bias, accuracy

def train_and_select(df):
    os.makedirs('saved_models', exist_ok=True)
    states = df['State'].unique()
    
    train_df, val_df = train_val_split(df, val_weeks=8)
    
    results = {}
    all_metrics = []
    
    for state in states:
        print(f"Training models for state: {state}")
        state_train = train_df[train_df['State'] == state]
        state_val = val_df[val_df['State'] == state]
        
        y_val = state_val['Total'].values
        if len(y_val) == 0:
            print(f"Not enough validation data for state {state}")
            continue
            
        models = {
            'ARIMA': ARIMAModel(),
            'Prophet': ProphetModel(),
            'XGBoost': XGBoostModel(),
            'LightGBM': LightGBMModel(),
            'LSTM': LSTMModel()
        }
        
        best_model_name = None
        best_rmse = float('inf')
        best_model = None
        
        for name, model in models.items():
            print(f"  Fitting {name}...")
            try:
                if name == 'Prophet':
                    model.fit(state_train)
                    preds = model.predict(state_val)
                elif name == 'LSTM':
                    model.fit(state_train)
                    preds = model.predict(state_val, state_train)
                else:
                    model.fit(state_train)
                    preds = model.predict(state_val)
                    
                # Handle NaNs in prediction
                if np.isnan(preds).any():
                    print(f"    {name} produced NaN predictions.")
                    preds = np.nan_to_num(preds)
                    
                # Reverse log transformation for true business metrics
                y_val_actual = np.expm1(y_val)
                preds_actual = np.expm1(preds)
                
                rmse, wape, bias, accuracy = evaluate_model(y_val_actual, preds_actual)
                print(f"    {name} RMSE: {rmse:.2f}, WAPE: {wape:.2f}%, Bias: {bias:.2f}%, Accuracy: {accuracy:.2f}%")
                
                all_metrics.append({
                    'State': state,
                    'Model': name,
                    'RMSE': rmse,
                    'WAPE (%)': wape,
                    'Forecast Bias (%)': bias,
                    'Forecast Accuracy (%)': accuracy
                })
                
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model_name = name
                    best_model = model
            except Exception as e:
                print(f"    Error training {name}: {e}")
                
        print(f"  Best model for {state}: {best_model_name} (RMSE: {best_rmse:.2f})")
        results[state] = best_model_name
        
        # Determine recent history for forecasting
        recent_history = state_train['Total'].values[-8:] if len(state_train) >= 8 else state_train['Total'].values
        
        artifact = {
            'model_name': best_model_name,
            'model': best_model,
            'last_train_row': state_train.iloc[-1] if not state_train.empty else None,
            'recent_history': recent_history,
            'last_date': state_train['Date'].iloc[-1] if not state_train.empty else None
        }
        # Add history to last_train_row for XGBoost
        if artifact['last_train_row'] is not None:
            artifact['last_train_row']['recent_history'] = recent_history

        joblib.dump(artifact, f"saved_models/{state.replace(' ', '_')}_best_model.pkl")
        
    pd.DataFrame(all_metrics).to_csv('saved_models/model_performance_report.csv', index=False)
    print("Performance report saved to 'saved_models/model_performance_report.csv'")
    return results

if __name__ == "__main__":
    filepath = "Forecasting Case- Study.xlsx - Sheet1.csv"
    print("Processing data...")
    df = process_data(filepath)
    print("Training models...")
    train_and_select(df)
    print("Done!")
