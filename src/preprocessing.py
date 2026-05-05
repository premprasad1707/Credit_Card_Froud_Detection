"""
preprocessing.py
Data cleaning, scaling, timestamp parsing, and outlier handling.
"""

import logging
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
import os

logger = logging.getLogger(__name__)
SCALER_DIR = "models"
os.makedirs(SCALER_DIR, exist_ok=True)


# ─── Cleaning ────────────────────────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    if removed:
        logger.info("Removed %d duplicate rows.", removed)
    return df


def handle_missing(df: pd.DataFrame, strategy: str = "mean") -> pd.DataFrame:
    """strategy: 'mean' | 'interpolate' | 'ffill'"""
    numeric = df.select_dtypes(include=[np.number]).columns
    if strategy == "mean":
        df[numeric] = df[numeric].fillna(df[numeric].mean())
    elif strategy == "interpolate":
        df[numeric] = df[numeric].interpolate(method="linear", limit_direction="both")
        df[numeric] = df[numeric].fillna(df[numeric].mean())
    else:  # ffill
        df[numeric] = df[numeric].ffill().bfill()
    logger.info("Missing values handled (%s strategy). Remaining NaN: %d", strategy, df.isnull().sum().sum())
    return df


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Try to convert object columns that look numeric."""
    for col in df.select_dtypes(include="object").columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass
    return df


# ─── Timestamp ───────────────────────────────────────────────────────────────

def parse_timestamp(df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    """Parse a timestamp column and extract hour / day / month / trend features."""
    df = df.copy()
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    df["ts_hour"] = df[ts_col].dt.hour
    df["ts_day"] = df[ts_col].dt.day
    df["ts_month"] = df[ts_col].dt.month
    df["ts_dayofweek"] = df[ts_col].dt.dayofweek
    df["ts_trend"] = (df[ts_col] - df[ts_col].min()).dt.total_seconds() / 3600  # hours since start
    logger.info("Timestamp features extracted from '%s'.", ts_col)
    return df


# ─── Outlier handling ────────────────────────────────────────────────────────

def remove_outliers_zscore(df: pd.DataFrame, feature_cols: list, threshold: float = 3.0) -> pd.DataFrame:
    before = len(df)
    z = np.abs(stats.zscore(df[feature_cols].fillna(0)))
    mask = (z < threshold).all(axis=1)
    df = df[mask].reset_index(drop=True)
    logger.info("Z-score outlier removal: removed %d rows.", before - len(df))
    return df


def remove_outliers_iqr(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    before = len(df)
    mask = pd.Series([True] * len(df), index=df.index)
    for col in feature_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        mask &= df[col].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    df = df[mask].reset_index(drop=True)
    logger.info("IQR outlier removal: removed %d rows.", before - len(df))
    return df


# ─── Scaling ─────────────────────────────────────────────────────────────────

def scale_features(
    df: pd.DataFrame,
    feature_cols: list,
    method: str = "standard",
    fit: bool = True,
) -> tuple:
    """
    Returns (scaled_df, scaler).
    method: 'standard' | 'minmax'
    fit: True for training, False for inference (loads saved scaler)
    """
    scaler_path = os.path.join(SCALER_DIR, f"scaler_{method}.pkl")
    if fit:
        scaler = StandardScaler() if method == "standard" else MinMaxScaler()
        df = df.copy()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        joblib.dump(scaler, scaler_path)
        logger.info("Fitted and saved %s scaler.", method)
    else:
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found at {scaler_path}. Run preprocessing with fit=True first.")
        scaler = joblib.load(scaler_path)
        df = df.copy()
        df[feature_cols] = scaler.transform(df[feature_cols])
        logger.info("Loaded and applied %s scaler.", method)
    return df, scaler


# ─── Full pipeline ────────────────────────────────────────────────────────────

def full_preprocess(
    df: pd.DataFrame,
    col_info: dict,
    missing_strategy: str = "mean",
    outlier_method: str = "iqr",
    scale_method: str = "standard",
    remove_out: bool = False,   # default False to keep all data for anomaly detection
) -> tuple:
    """
    Returns (clean_df, feature_cols, scaler).
    """
    df = remove_duplicates(df)
    df = fix_dtypes(df)
    df = handle_missing(df, strategy=missing_strategy)

    ts_col = col_info.get("timestamp_col")
    if ts_col and ts_col in df.columns:
        df = parse_timestamp(df, ts_col)

    feature_cols = col_info["feature_cols"].copy()
    # Add any newly created ts_ columns
    ts_extras = [c for c in df.columns if c.startswith("ts_") and c != ts_col]
    feature_cols += ts_extras

    if remove_out and feature_cols:
        if outlier_method == "iqr":
            df = remove_outliers_iqr(df, feature_cols)
        else:
            df = remove_outliers_zscore(df, feature_cols)

    df, scaler = scale_features(df, feature_cols, method=scale_method, fit=True)
    return df, feature_cols, scaler
