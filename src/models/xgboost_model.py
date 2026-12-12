import numpy as np
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit


class XGBoostModel:
    def __init__(self):
        self.model = xgb.XGBRegressor(random_state=42)
        self.features = [
            "lag_1",
            "lag_2",
            "lag_4",
            "lag_8",
            "rolling_mean_4",
            "rolling_std_4",
            "month",
            "weekofyear",
        ]

    def fit(self, train_df, target_col="Total"):
        X = train_df[self.features]
        y = train_df[target_col]

        param_dist = {
            "n_estimators": [50, 100, 150],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [3, 4, 5],
        }

        # Use TimeSeriesSplit to prevent data leakage during CV
        tscv = TimeSeriesSplit(n_splits=3)

        # We wrap it in a try-except in case a state has too few rows for CV
        try:
            search = RandomizedSearchCV(
                self.model,
                param_distributions=param_dist,
                n_iter=5,
                cv=tscv,
                random_state=42,
                n_jobs=-1,
            )
            search.fit(X, y)
            self.model = search.best_estimator_
        except ValueError:
            # Fallback to default params if too little data
            self.model = xgb.XGBRegressor(
                n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
            )
            self.model.fit(X, y)

    def predict(self, val_df, target_col="Total"):
        X_val = val_df[self.features]
        return self.model.predict(X_val)

    def forecast(self, steps, last_train_row):
        """
        Forecasting with XGBoost requires iterative prediction
        because future lags depend on previous predictions.
        """
        predictions = []
        current_row = last_train_row.copy()

        # We need to simulate the rolling features and lags for each step
        # For simplicity, if we don't have true rolling state, we can maintain a history
        # Let's assume we have a simple array to represent the last 8 target values
        history = list(current_row["recent_history"]) if "recent_history" in current_row else []
        if not history:
            # Fallback if recent_history is not provided
            return np.zeros(steps)

        current_month = current_row["month"]
        current_week = current_row["weekofyear"]

        for step in range(steps):
            # Update date features
            current_week += 1
            if current_week > 52:
                current_week = 1

            # Create feature vector
            lag_1 = history[-1]
            lag_2 = history[-2] if len(history) >= 2 else history[0]
            lag_4 = history[-4] if len(history) >= 4 else history[0]
            lag_8 = history[-8] if len(history) >= 8 else history[0]
            rolling_mean_4 = np.mean(history[-4:])
            rolling_std_4 = np.std(history[-4:]) if len(history[-4:]) > 1 else 0.0

            X_pred = np.array(
                [
                    [
                        lag_1,
                        lag_2,
                        lag_4,
                        lag_8,
                        rolling_mean_4,
                        rolling_std_4,
                        current_month,
                        current_week,
                    ]
                ]
            )
            pred = self.model.predict(X_pred)[0]

            predictions.append(pred)
            history.append(pred)

        return np.array(predictions)
