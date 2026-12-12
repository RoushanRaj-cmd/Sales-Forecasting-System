import logging

import pandas as pd
from prophet import Prophet

# Suppress prophet logs
logging.getLogger("cmdstanpy").disabled = True


class ProphetModel:
    def __init__(self):
        self.model = Prophet()

    def fit(self, train_df, target_col="Total", date_col="Date"):
        # Prophet requires columns to be named 'ds' and 'y'
        df_prophet = train_df[[date_col, target_col]].rename(
            columns={date_col: "ds", target_col: "y"}
        )
        # Ensure 'ds' is datetime
        df_prophet["ds"] = pd.to_datetime(df_prophet["ds"])
        self.model = Prophet(weekly_seasonality=True, yearly_seasonality=True)
        self.model.fit(df_prophet)

    def predict(self, val_df, date_col="Date"):
        df_val_prophet = val_df[[date_col]].rename(columns={date_col: "ds"})
        df_val_prophet["ds"] = pd.to_datetime(df_val_prophet["ds"])
        forecast = self.model.predict(df_val_prophet)
        return forecast["yhat"].values

    def forecast(self, steps, last_date):
        # Generate future dates
        future_dates = pd.date_range(start=last_date, periods=steps + 1, freq="W-MON")[1:]
        future_df = pd.DataFrame({"ds": future_dates})
        forecast = self.model.predict(future_df)
        return forecast["yhat"].values
