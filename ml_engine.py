import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

def auto_clean_data(df):
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()
    for col in cleaned.columns:
        if pd.api.types.is_numeric_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
        else:
            mode_val = cleaned[col].mode()
            cleaned[col] = cleaned[col].fillna(mode_val[0] if not mode_val.empty else "Unknown")
    return cleaned

def forecast_metric(df, date_col, target_col, days=30):
    temp = df[[date_col, target_col]].dropna().copy()
    temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
    temp = temp.dropna().sort_values(date_col)
    if len(temp) < 5:
        return None
    temp["Day_Index"] = (temp[date_col] - temp[date_col].min()).dt.days
    X = temp[["Day_Index"]]
    y = temp[target_col]
    model = LinearRegression()
    model.fit(X, y)
    last_day = temp["Day_Index"].max()
    future_indices = np.arange(last_day + 1, last_day + days + 1).reshape(-1, 1)
    future_preds = model.predict(future_indices)
    future_dates = pd.date_range(start=temp[date_col].max() + pd.Timedelta(days=1), periods=days)
    forecast_df = pd.DataFrame({date_col: future_dates, target_col: future_preds, "Type": "Forecast"})
    temp["Type"] = "Historical"
    return pd.concat([temp[[date_col, target_col, "Type"]], forecast_df], ignore_index=True)

def detect_anomalies(df, target_col):
    mean = df[target_col].mean()
    std = df[target_col].std()
    if std == 0 or pd.isna(std):
        return pd.DataFrame()
    z_scores = (df[target_col] - mean) / std
    return df[np.abs(z_scores) > 2.5]