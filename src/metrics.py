"""Forecasting error and accuracy metrics (RMSE, WAPE, Bias, Accuracy)."""

from typing import Tuple

import numpy as np


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute (RMSE, WAPE %, Forecast Bias %, Forecast Accuracy %)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    epsilon = 1e-8
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    total_actual = float(np.sum(y_t)) + epsilon
    wape = float((np.sum(np.abs(y_t - y_p)) / total_actual) * 100.0)
    bias = float((np.sum(y_p - y_t) / total_actual) * 100.0)
    accuracy = float(max(0.0, 100.0 - wape))
    return rmse, wape, bias, accuracy
