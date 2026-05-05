"""
insights.py
Automated insight generation: correlation, feature analysis, anomaly clustering.
"""

import logging
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


def compute_correlation(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    return df[feature_cols].corr()


def plot_correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="RdBu_r",
        title="Feature Correlation Matrix", aspect="auto",
    )
    fig.update_layout(template="plotly_dark")
    return fig


def plot_feature_distribution(df: pd.DataFrame, feature_cols: list, target_col: str = None) -> go.Figure:
    """Violin plot of top-6 features, optionally split by anomaly label."""
    cols = feature_cols[:6]
    fig = go.Figure()
    palette = px.colors.qualitative.Bold
    for i, col in enumerate(cols):
        if target_col and target_col in df.columns:
            for label, group in df.groupby(target_col):
                fig.add_trace(go.Violin(
                    x=[col] * len(group),
                    y=group[col],
                    name=f"{'Anomaly' if label == 1 else 'Normal'}",
                    box_visible=True,
                    meanline_visible=True,
                    legendgroup=str(label),
                    showlegend=(i == 0),
                    line_color=palette[label % len(palette)],
                ))
        else:
            fig.add_trace(go.Violin(
                x=[col] * len(df), y=df[col],
                name=col, box_visible=True, meanline_visible=True,
                line_color=palette[i % len(palette)],
            ))
    fig.update_layout(
        title="Feature Distributions",
        template="plotly_dark", violinmode="group",
    )
    return fig


def plot_anomaly_scatter(df: pd.DataFrame, x_col: str, y_col: str, anomaly_col: str) -> go.Figure:
    normal = df[df[anomaly_col] == 0]
    anoms = df[df[anomaly_col] == 1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=normal[x_col], y=normal[y_col], mode="markers",
        marker=dict(color="#06d6a0", opacity=0.5, size=4),
        name="Normal",
    ))
    fig.add_trace(go.Scatter(
        x=anoms[x_col], y=anoms[y_col], mode="markers",
        marker=dict(color="#ff6b6b", size=8, symbol="x"),
        name="Anomaly",
    ))
    fig.update_layout(
        title=f"Anomaly Scatter: {x_col} vs {y_col}",
        xaxis_title=x_col, yaxis_title=y_col,
        template="plotly_dark",
    )
    return fig


def cluster_anomalies(df: pd.DataFrame, feature_cols: list, n_clusters: int = 3) -> pd.DataFrame:
    """KMeans cluster the anomaly points and return with cluster labels."""
    X = df[[c for c in feature_cols if c in df.columns]].fillna(0)
    km = KMeans(n_clusters=min(n_clusters, len(df)), random_state=42, n_init=10)
    df = df.copy()
    df["Anomaly_Cluster"] = km.fit_predict(X)
    return df


def plot_asi_over_time(df: pd.DataFrame) -> go.Figure:
    """Line chart of Composite_ASI with threshold line."""
    if "Composite_ASI" not in df.columns:
        return None
    threshold = df["Composite_ASI"].mean() + 2 * df["Composite_ASI"].std()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(df))), y=df["Composite_ASI"],
        mode="lines", line=dict(color="#00d4ff", width=1.5),
        name="Composite ASI",
    ))
    fig.add_hline(y=threshold, line_dash="dash", line_color="#ff6b6b",
                  annotation_text="Anomaly Threshold")
    fig.update_layout(
        title="Anomaly Score Index (ASI) Over Time",
        xaxis_title="Sample Index", yaxis_title="ASI",
        template="plotly_dark",
    )
    return fig


def generate_text_insights(df: pd.DataFrame, feature_cols: list, corr: pd.DataFrame,
                            target_col: str = None) -> list:
    """Automated narrative insights."""
    insights = []

    # 1. Highest-correlation pair with anomaly
    if target_col and target_col in corr.columns:
        top = corr[target_col].abs().drop(target_col, errors="ignore").nlargest(1)
        if not top.empty:
            feat, r = top.index[0], top.iloc[0]
            direction = "positively" if corr.loc[feat, target_col] > 0 else "negatively"
            insights.append(
                f"🔍 **{feat}** is {direction} correlated with anomalies (|r| = {r:.2f}), "
                "making it the most informative predictor."
            )

    # 2. ASI spikes
    if "Composite_ASI" in df.columns:
        threshold = df["Composite_ASI"].mean() + 2 * df["Composite_ASI"].std()
        n_spikes = (df["Composite_ASI"] > threshold).sum()
        pct = n_spikes / len(df) * 100
        insights.append(
            f"⚡ **{n_spikes}** samples ({pct:.1f}%) exceed the 2-σ Anomaly Score Index threshold, "
            "indicating significant deviations from normal behaviour."
        )

    # 3. Feature-level anomaly
    for col in feature_cols[:3]:
        q99 = df[col].quantile(0.99)
        n_extreme = (df[col] > q99).sum()
        if n_extreme > 0:
            insights.append(
                f"📊 **{col}** has {n_extreme} extreme values above its 99th percentile "
                f"({q99:.3f}), suggesting potential anomaly sources."
            )

    # 4. Inter-feature correlation
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    max_corr = upper.stack().abs().nlargest(1)
    if not max_corr.empty:
        pair = max_corr.index[0]
        val = max_corr.iloc[0]
        if val > 0.7:
            insights.append(
                f"🔗 Strong correlation ({val:.2f}) between **{pair[0]}** and **{pair[1]}** — "
                "consider dimensionality reduction or feature selection."
            )

    # 5. Class imbalance
    if target_col and target_col in df.columns:
        rate = df[target_col].mean() * 100
        if rate < 10:
            insights.append(
                f"⚠️ Severe class imbalance: only **{rate:.1f}%** of samples are anomalies. "
                "Ensure SMOTE or class weighting is applied during training."
            )

    return insights
