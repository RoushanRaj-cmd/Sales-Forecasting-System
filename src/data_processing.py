import pandas as pd
import numpy as np

def clean_total_column(df, col_name='Total'):
    """Clean the Total column by removing spaces, commas and converting to float."""
    df[col_name] = df[col_name].astype(str).str.replace(r'[^\d.]', '', regex=True)
    df[col_name] = pd.to_numeric(df[col_name], errors='coerce')
    return df

def aggregate_weekly(df, date_col='Date', target_col='Total', state_col='State'):
    """Parse dates, set as index and aggregate target to weekly frequency per state."""
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=False, errors='coerce')
    df = df.sort_values(by=[state_col, date_col])
    state_dfs = []
    for state, group in df.groupby(state_col):
        group = group.set_index(date_col)
        # Resampling to weekly frequency
        weekly = group[[target_col]].resample('W-MON').sum()
        
        # Counting non-missing observations to detect true 0s vs missing periods
        weekly_counts = group[[target_col]].resample('W-MON').count()
        weekly[target_col] = np.where(weekly_counts[target_col] == 0, np.nan, weekly[target_col])
        
        # Using only forward fill (ffill) to ensure no future data leaks into the past
        weekly[target_col] = weekly[target_col].ffill()
        
        weekly[state_col] = state
        weekly = weekly.reset_index()
        state_dfs.append(weekly)
        
    return pd.concat(state_dfs, ignore_index=True)

def engineer_features(df, date_col='Date', target_col='Total', state_col='State'):
    """Add lags, rolling windows, and time features."""
    df = df.sort_values(by=[state_col, date_col])
    
    # Time features
    df['month'] = df[date_col].dt.month
    df['weekofyear'] = df[date_col].dt.isocalendar().week.astype(int)
    
    features_dfs = []
    for state, group in df.groupby(state_col):
        group = group.copy()
        # Lags
        for lag in [1, 2, 4, 8]:
            group[f'lag_{lag}'] = group[target_col].shift(lag)
            
        # Rolling stats
        group['rolling_mean_4'] = group[target_col].shift(1).rolling(window=4).mean()
        group['rolling_std_4'] = group[target_col].shift(1).rolling(window=4).std()
        
        features_dfs.append(group)
        
    df_features = pd.concat(features_dfs, ignore_index=True)
    
    # Dropping NAs caused by shifting (dropping the first 8 weeks) to strictly prevent data leakage
    df_features = df_features.dropna()
    return df_features

def train_val_split(df, state_col='State', date_col='Date', val_weeks=8):
    """Split data into train and validation sets (last val_weeks for validation)."""
    train_dfs = []
    val_dfs = []
    
    for state, group in df.groupby(state_col):
        group = group.sort_values(by=date_col)
        train_len = len(group) - val_weeks
        if train_len > 0:
            train_dfs.append(group.iloc[:train_len])
            val_dfs.append(group.iloc[train_len:])
        else:
            train_dfs.append(group)
            
    train_df = pd.concat(train_dfs, ignore_index=True)
    val_df = pd.concat(val_dfs, ignore_index=True) if val_dfs else pd.DataFrame()
    
    return train_df, val_df

def process_data(filepath):
    """Full preprocessing pipeline."""
    df = pd.read_csv(filepath)
    df = clean_total_column(df)
    df = aggregate_weekly(df)
    
    # Applying log transformation to stabilize variance (crucial for states with massive sales)
    df['Total'] = np.log1p(df['Total'])
    
    df = engineer_features(df)
    return df

if __name__ == "__main__":
    filepath = "Forecasting Case- Study.xlsx - Sheet1.csv"
    df_processed = process_data(filepath)
    print("Data processed successfully. Shape:", df_processed.shape)
    train_df, val_df = train_val_split(df_processed)
    print(f"Train shape: {train_df.shape}, Val shape: {val_df.shape}")
