"""
predict.py
Single-point and batch prediction utilities for the Prediction page.
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


def predict_single(model, feature_vector: dict, feature_cols: list) -> dict:
    """
    Given a dict of feature values, return prediction + confidence.
    Works for supervised classifiers with predict_proba.
    """
    row = pd.DataFrame([{c: feature_vector.get(c, 0.0) for c in feature_cols}])
    pred = int(model.predict(row)[0])
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(row)[0][pred])
    else:
        prob = 1.0
    return {
        "prediction": pred,
        "label": "🚨 ANOMALY" if pred == 1 else "✅ Normal",
        "confidence": round(prob * 100, 1),
        "anomaly_probability": round(
            float(model.predict_proba(row)[0][1]) * 100 if hasattr(model, "predict_proba") else pred * 100,
            1,
        ),
    }


def predict_batch(model, df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Batch predict for uploaded CSV."""
    X = df[[c for c in feature_cols if c in df.columns]].fillna(0)
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else preds.astype(float)
    df = df.copy()
    df["Predicted_Anomaly"] = preds
    df["Anomaly_Probability"] = (probs * 100).round(2)
    df["Label"] = df["Predicted_Anomaly"].map({0: "Normal", 1: "Anomaly"})
    return df


def get_risk_level(anomaly_prob: float) -> str:
    if anomaly_prob < 30:
        return "🟢 Low"
    elif anomaly_prob < 65:
        return "🟡 Medium"
    else:
        return "🔴 High"
