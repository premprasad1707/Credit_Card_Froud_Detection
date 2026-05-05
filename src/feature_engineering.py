"""
feature_engineering.py
Creates rolling, lag, difference, and ASI (Anomaly Score Index) features.
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def add_rolling_features(df: pd.DataFrame, feature_cols: list, window: int = 5) -> pd.DataFrame:
    """Rolling mean and standard deviation for each feature."""
    df = df.copy()
    for col in feature_cols:
        df[f"{col}_roll_mean_{window}"] = df[col].rolling(window, min_periods=1).mean()
        df[f"{col}_roll_std_{window}"] = df[col].rolling(window, min_periods=1).std().fillna(0)
    logger.info("Added rolling features (window=%d) for %d columns.", window, len(feature_cols))
    return df


def add_lag_features(df: pd.DataFrame, feature_cols: list, lags: int = 2) -> pd.DataFrame:
    """Lag features t-1, t-2, …"""
    df = df.copy()
    for col in feature_cols:
        for lag in range(1, lags + 1):
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)
    df = df.bfill().fillna(0)
    logger.info("Added %d lag features for %d columns.", lags, len(feature_cols))
    return df


def add_diff_features(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """First-order difference: current - previous."""
    df = df.copy()
    for col in feature_cols:
        df[f"{col}_diff"] = df[col].diff().fillna(0)
    logger.info("Added difference features for %d columns.", len(feature_cols))
    return df


def add_asi(df: pd.DataFrame, feature_cols: list, window: int = 5) -> pd.DataFrame:
    """
    Anomaly Score Index (ASI):
        ASI_col = |value - rolling_mean| / (rolling_std + ε)
    Also computes a composite ASI across all features.
    """
    df = df.copy()
    asi_cols = []
    for col in feature_cols:
        rmean_col = f"{col}_roll_mean_{window}"
        rstd_col = f"{col}_roll_std_{window}"
        if rmean_col not in df.columns:
            df[rmean_col] = df[col].rolling(window, min_periods=1).mean()
            df[rstd_col] = df[col].rolling(window, min_periods=1).std().fillna(0)
        asi_name = f"{col}_ASI"
        df[asi_name] = (df[col] - df[rmean_col]).abs() / (df[rstd_col] + 1e-8)
        asi_cols.append(asi_name)

    # Composite ASI = mean across all feature ASIs
    df["Composite_ASI"] = df[asi_cols].mean(axis=1)
    logger.info("Computed ASI for %d features. Composite_ASI added.", len(feature_cols))
    return df


def get_all_engineered_cols(df_before: pd.DataFrame, df_after: pd.DataFrame) -> list:
    """Return list of new columns added by feature engineering."""
    return [c for c in df_after.columns if c not in df_before.columns]


def build_features(
    df: pd.DataFrame,
    feature_cols: list,
    window: int = 5,
    lags: int = 2,
) -> tuple:
    """
    Full feature engineering pipeline.
    Returns (enriched_df, all_feature_cols).
    """
    orig_cols = list(df.columns)
    df = add_rolling_features(df, feature_cols, window)
    df = add_lag_features(df, feature_cols, lags)
    df = add_diff_features(df, feature_cols)
    df = add_asi(df, feature_cols, window)
    df = df.fillna(0)

    new_cols = get_all_engineered_cols(pd.DataFrame(columns=orig_cols), df)
    all_feat_cols = feature_cols + [c for c in new_cols if c not in feature_cols]
    logger.info("Feature engineering complete. Total features: %d", len(all_feat_cols))
    return df, all_feat_cols
