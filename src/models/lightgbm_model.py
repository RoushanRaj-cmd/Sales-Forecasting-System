import lightgbm as lgb
import numpy as np
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit


class LightGBMModel:
    def __init__(self):
        self.model = lgb.LGBMRegressor(random_state=42, verbose=-1)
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
            "max_depth": [3, 5, 7],
            "num_leaves": [15, 31, 63],
        }

        tscv = TimeSeriesSplit(n_splits=3)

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
            self.model = lgb.LGBMRegressor(
                n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, verbose=-1
            )
            self.model.fit(X, y)

    def predict(self, val_df, target_col="Total"):
        X_val = val_df[self.features]
        return self.model.predict(X_val)

    def forecast(self, steps, last_train_row):
        """Iterative forecasting for LightGBM"""
        predictions = []
        current_row = last_train_row.copy()

        history = list(current_row["recent_history"]) if "recent_history" in current_row else []
        if not history:
            return np.zeros(steps)

        current_month = current_row["month"]
        current_week = current_row["weekofyear"]

        for step in range(steps):
            current_week += 1
            if current_week > 52:
                current_week = 1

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
