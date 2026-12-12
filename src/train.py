"""Model tournament training script evaluating 5 forecasting families per state."""

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

# Allow running as either `python src/train.py` or `python -m src.train`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_processing import DEFAULT_DATA_PATH, process_data, train_val_split  # noqa: E402
from metrics import evaluate_model  # noqa: E402

warnings.filterwarnings("ignore")


def _build_candidate_models():
    from models.arima_model import ARIMAModel
    from models.lightgbm_model import LightGBMModel
    from models.lstm_model import LSTMModel
    from models.prophet_model import ProphetModel
    from models.xgboost_model import XGBoostModel

    return {
        "ARIMA": ARIMAModel(),
        "Prophet": ProphetModel(),
        "XGBoost": XGBoostModel(),
        "LightGBM": LightGBMModel(),
        "LSTM": LSTMModel(),
    }


def train_and_select(
    df: pd.DataFrame,
    output_dir: Path = Path("saved_models"),
    target_states: Optional[List[str]] = None,
    val_weeks: int = 8,
) -> Dict[str, str]:
    """Train all candidate models per state and serialize the lowest-RMSE winner."""
    output_dir.mkdir(parents=True, exist_ok=True)
    states = target_states or list(df["State"].unique())
    train_df, val_df = train_val_split(df, val_weeks=val_weeks)

    results: Dict[str, str] = {}
    all_metrics = []

    for state in states:
        state_train = train_df[train_df["State"] == state]
        state_val = val_df[val_df["State"] == state]
        y_val = state_val["Total"].values
        if len(y_val) == 0:
            continue

        best_model_name = None
        best_rmse = float("inf")
        best_model = None

        for name, model in _build_candidate_models().items():
            try:
                model.fit(state_train)
                preds = (
                    model.predict(state_val, state_train)
                    if name == "LSTM"
                    else model.predict(state_val)
                )
                if np.isnan(preds).any():
                    preds = np.nan_to_num(preds)

                rmse, wape, bias, accuracy = evaluate_model(np.expm1(y_val), np.expm1(preds))
                all_metrics.append(
                    {
                        "State": state,
                        "Model": name,
                        "RMSE": rmse,
                        "WAPE (%)": wape,
                        "Forecast Bias (%)": bias,
                        "Forecast Accuracy (%)": accuracy,
                    }
                )
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model_name = name
                    best_model = model
            except Exception as exc:
                print(f"  [{state}] Skipping {name}: {exc}")

        if best_model is None:
            continue

        results[state] = best_model_name

        # Refit the winning model on the full state history so production forecasts start at t+1.
        state_full = df[df["State"] == state].sort_values(by="Date")
        try:
            refit_model = _build_candidate_models()[best_model_name]
            refit_model.fit(state_full)
            production_model = refit_model
            anchor_df = state_full
        except Exception:
            production_model = best_model
            anchor_df = state_train

        recent_history = (
            anchor_df["Total"].values[-8:] if len(anchor_df) >= 8 else anchor_df["Total"].values
        )
        last_row = anchor_df.iloc[-1].copy() if not anchor_df.empty else None
        if last_row is not None:
            last_row["recent_history"] = recent_history

        artifact = {
            "model_name": best_model_name,
            "model": production_model,
            "last_train_row": last_row,
            "recent_history": recent_history,
            "last_date": anchor_df["Date"].iloc[-1] if not anchor_df.empty else None,
        }
        joblib.dump(artifact, output_dir / f"{state.replace(' ', '_')}_best_model.pkl")

    if all_metrics and not target_states:
        pd.DataFrame(all_metrics).to_csv(output_dir / "model_performance_report.csv", index=False)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Train state-level sales forecasting models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("saved_models"))
    parser.add_argument("--state", nargs="+", help="Optional subset of state names to train.")
    parser.add_argument("--val-weeks", type=int, default=8)
    args = parser.parse_args()

    df = process_data(args.data)
    winners = train_and_select(
        df, output_dir=args.output_dir, target_states=args.state, val_weeks=args.val_weeks
    )
    print(f"Trained {len(winners)} state model(s) into {os.fspath(args.output_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
