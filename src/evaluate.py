"""
evaluate.py
Metrics, confusion matrix, ROC-AUC, feature importance plots.
"""

import logging
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve,
)

logger = logging.getLogger(__name__)


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    m = {
        "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1 Score":  round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_prob is not None:
        try:
            m["ROC-AUC"] = round(roc_auc_score(y_true, y_prob), 4)
        except Exception:
            m["ROC-AUC"] = "N/A"
    return m


def plot_confusion_matrix(y_true, y_pred) -> go.Figure:
    cm = confusion_matrix(y_true, y_pred)
    fig = px.imshow(
        cm, text_auto=True, color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual"),
        x=["Normal", "Anomaly"], y=["Normal", "Anomaly"],
        title="Confusion Matrix",
    )
    fig.update_layout(template="plotly_dark")
    return fig


def plot_roc_curve(y_true, y_prob, model_name: str = "") -> go.Figure:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                             line=dict(color="#00d4ff", width=2),
                             name=f"{model_name} (AUC={auc:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(color="gray", dash="dash"), name="Random"))
    fig.update_layout(
        title="ROC Curve", xaxis_title="FPR", yaxis_title="TPR",
        template="plotly_dark",
    )
    return fig


def plot_feature_importance(model, feature_cols: list, model_name: str) -> go.Figure | None:
    try:
        if hasattr(model, "named_steps"):
            inner = model.named_steps.get("clf", model)
        else:
            inner = model
        imps = inner.feature_importances_
        fi = pd.Series(imps, index=feature_cols).nlargest(20).sort_values()
        fig = go.Figure(go.Bar(
            x=fi.values, y=fi.index, orientation="h",
            marker=dict(color=fi.values, colorscale="Plasma"),
        ))
        fig.update_layout(
            title=f"Feature Importance – {model_name}",
            xaxis_title="Importance", template="plotly_dark", height=500,
        )
        return fig
    except AttributeError:
        return None


def compare_supervised_models(results: dict, X_test, y_test) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        model = res["model"]
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        m = compute_metrics(y_test, y_pred, y_prob)
        m["Model"] = name
        m["CV F1"] = round(res["cv_f1"], 4)
        rows.append(m)
    return pd.DataFrame(rows).set_index("Model")


def plot_model_comparison_bar(cmp_df: pd.DataFrame) -> go.Figure:
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
    metrics = [m for m in metrics if m in cmp_df.columns]
    fig = go.Figure()
    palette = px.colors.qualitative.Bold
    for i, model in enumerate(cmp_df.index):
        fig.add_trace(go.Bar(
            name=model,
            x=metrics,
            y=[cmp_df.loc[model, m] for m in metrics],
            marker_color=palette[i % len(palette)],
        ))
    fig.update_layout(
        barmode="group", title="Supervised Model Comparison",
        template="plotly_dark", yaxis_range=[0, 1],
    )
    return fig
