"""
data_loader.py
Handles CSV loading, basic type inference, and dataset summary for the
Anomaly Detection dashboard.
"""

import os
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_PATH = "data/anomaly_detection.csv"


# ─── Public API ─────────────────────────────────────────────────────────────

def load_data(filepath: str = DEFAULT_PATH) -> pd.DataFrame:
    """Load CSV from disk.  Raises FileNotFoundError with a helpful message."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n\n"
            "Download the dataset from Kaggle:\n"
            "  https://www.kaggle.com/datasets/dileep070/anomaly-detection\n"
            "and place the CSV file in the  data/  folder."
        )
    df = pd.read_csv(filepath)
    logger.info("Loaded dataset: %d rows × %d columns", *df.shape)
    return df


def auto_detect_columns(df: pd.DataFrame) -> dict:
    """
    Heuristically detect special column roles:
      - timestamp_col  : first datetime-like column
      - target_col     : binary 0/1 column most likely to be the label
      - feature_cols   : numeric columns excluding the above
    """
    result = {"timestamp_col": None, "target_col": None, "feature_cols": []}

    # Timestamp detection
    for col in df.columns:
        if df[col].dtype == "object":
            try:
                pd.to_datetime(df[col].head(100))
                result["timestamp_col"] = col
                break
            except Exception:
                pass
        elif "time" in col.lower() or "date" in col.lower() or "ts" == col.lower():
            result["timestamp_col"] = col
            break

    # Target detection: binary numeric column named label/target/anomaly/class
    binary_candidates = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if df[c].nunique() == 2 and set(df[c].dropna().unique()).issubset({0, 1})
    ]
    label_keywords = ["label", "target", "anomaly", "class", "flag", "fraud"]
    for kw in label_keywords:
        for c in binary_candidates:
            if kw in c.lower():
                result["target_col"] = c
                break
        if result["target_col"]:
            break
    if not result["target_col"] and binary_candidates:
        result["target_col"] = binary_candidates[-1]

    # Feature columns
    exclude = {result["timestamp_col"], result["target_col"]}
    result["feature_cols"] = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in exclude
    ]

    logger.info("Auto-detected columns: %s", result)
    return result


def get_dataset_summary(df: pd.DataFrame, col_info: dict) -> dict:
    """Return a KPI-style summary dict."""
    target = col_info.get("target_col")
    total = len(df)
    if target and target in df.columns:
        n_anomalies = int(df[target].sum())
        anomaly_rate = round(n_anomalies / total * 100, 2)
    else:
        n_anomalies = "N/A"
        anomaly_rate = "N/A"

    numeric = df[col_info["feature_cols"]]
    most_affected = numeric.std().idxmax() if not numeric.empty else "N/A"

    return {
        "total_records": total,
        "total_anomalies": n_anomalies,
        "anomaly_rate": anomaly_rate,
        "most_affected_feature": most_affected,
        "n_features": len(col_info["feature_cols"]),
        "has_labels": target is not None,
        "has_timestamp": col_info.get("timestamp_col") is not None,
    }
