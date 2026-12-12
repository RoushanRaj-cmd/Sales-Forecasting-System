"""Data cleaning, weekly resampling, leakage-safe feature engineering, and splitting."""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path("data/sales_data.csv")


def clean_total_column(df: pd.DataFrame, col_name: str = "Total") -> pd.DataFrame:
    """Strip currency/formatting characters from the target column and coerce to float."""
    out = df.copy()
    out[col_name] = out[col_name].astype(str).str.replace(r"[^\d.]", "", regex=True)
    out[col_name] = pd.to_numeric(out[col_name], errors="coerce")
    return out


def aggregate_weekly(
    df: pd.DataFrame,
    date_col: str = "Date",
    target_col: str = "Total",
    state_col: str = "State",
) -> pd.DataFrame:
    """Aggregate daily observations to Monday-anchored weekly totals per state."""
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], dayfirst=False, errors="coerce")
    work = work.dropna(subset=[date_col]).sort_values(by=[state_col, date_col])

    state_dfs = []
    for state, group in work.groupby(state_col):
        indexed = group.set_index(date_col)
        weekly = indexed[[target_col]].resample("W-MON").sum()
        weekly_counts = indexed[[target_col]].resample("W-MON").count()
        weekly[target_col] = np.where(weekly_counts[target_col] == 0, np.nan, weekly[target_col])
        # Forward-fill only to prevent future information leakage.
        weekly[target_col] = weekly[target_col].ffill()
        weekly[state_col] = state
        state_dfs.append(weekly.reset_index())

    return pd.concat(state_dfs, ignore_index=True)


def engineer_features(
    df: pd.DataFrame,
    date_col: str = "Date",
    target_col: str = "Total",
    state_col: str = "State",
) -> pd.DataFrame:
    """Generate calendar features, autoregressive lags, and shifted rolling statistics."""
    work = df.sort_values(by=[state_col, date_col]).copy()
    work["month"] = work[date_col].dt.month
    work["weekofyear"] = work[date_col].dt.isocalendar().week.astype(int)

    feature_dfs = []
    for _, group in work.groupby(state_col):
        g = group.copy()
        for lag in (1, 2, 4, 8):
            g[f"lag_{lag}"] = g[target_col].shift(lag)
        g["rolling_mean_4"] = g[target_col].shift(1).rolling(window=4).mean()
        g["rolling_std_4"] = g[target_col].shift(1).rolling(window=4).std()
        feature_dfs.append(g)

    return pd.concat(feature_dfs, ignore_index=True).dropna()


def train_val_split(
    df: pd.DataFrame,
    state_col: str = "State",
    date_col: str = "Date",
    val_weeks: int = 8,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the final `val_weeks` chronological observations per state."""
    train_dfs = []
    val_dfs = []

    for _, group in df.groupby(state_col):
        ordered = group.sort_values(by=date_col)
        train_len = len(ordered) - val_weeks
        if train_len > 0:
            train_dfs.append(ordered.iloc[:train_len])
            val_dfs.append(ordered.iloc[train_len:])
        else:
            train_dfs.append(ordered)

    train_df = pd.concat(train_dfs, ignore_index=True)
    val_df = pd.concat(val_dfs, ignore_index=True) if val_dfs else pd.DataFrame()
    return train_df, val_df


def process_data(filepath: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Execute full cleaning, weekly aggregation, log1p scaling, and feature engineering."""
    df = pd.read_csv(filepath)
    df = clean_total_column(df)
    df = aggregate_weekly(df)
    df["Total"] = np.log1p(df["Total"])
    return engineer_features(df)
