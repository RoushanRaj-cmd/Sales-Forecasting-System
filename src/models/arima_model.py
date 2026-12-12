import warnings

from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


class ARIMAModel:
    def __init__(self, order=(1, 1, 1), seasonal_order=(1, 1, 1, 4)):
        self.order = order
        self.seasonal_order = seasonal_order
        self.model = None
        self.fitted_model = None

    def fit(self, train_df, target_col="Total"):
        y = train_df[target_col].values
        self.model = SARIMAX(
            y,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.fitted_model = self.model.fit(disp=False)

    def predict(self, val_df, target_col="Total"):
        steps = len(val_df)
        forecast = self.fitted_model.get_forecast(steps=steps)
        return forecast.predicted_mean

    def forecast(self, steps):
        forecast = self.fitted_model.get_forecast(steps=steps)
        return forecast.predicted_mean
