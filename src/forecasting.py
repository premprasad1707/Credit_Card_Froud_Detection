"""
forecasting.py
Time-series forecasting with Prophet and LSTM.
Highlights potential anomaly zones in forecast charts.
"""

import warnings
import logging
import numpy as np
import pandas as pd
import plotly.graph_objects as go

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _highlight_anomaly_zones(fig: go.Figure, forecast_df: pd.DataFrame, x_col: str, y_col: str, threshold_mult: float = 1.5):
    """Add red shading where forecasted value is an anomaly zone (>threshold_mult * std above mean)."""
    mean_y = forecast_df[y_col].mean()
    std_y = forecast_df[y_col].std()
    threshold = mean_y + threshold_mult * std_y

    anomaly_rows = forecast_df[forecast_df[y_col] > threshold]
    for _, row in anomaly_rows.iterrows():
        fig.add_vrect(
            x0=row[x_col], x1=row[x_col],
            fillcolor="rgba(255,80,80,0.15)", line_width=0,
            annotation_text="⚠", annotation_position="top left",
        )
    return fig


# ─── Prophet ─────────────────────────────────────────────────────────────────

def forecast_prophet(
    df: pd.DataFrame,
    value_col: str,
    periods: int = 10,
    ts_col: str = None,
) -> tuple:
    """
    Prophet forecast.
    If ts_col is None, uses integer index as time axis.
    Returns (forecast_df, fig).
    """
    try:
        from prophet import Prophet
    except ImportError:
        raise ImportError("Install prophet: pip install prophet")

    if ts_col and ts_col in df.columns:
        prophet_df = df[[ts_col, value_col]].rename(columns={ts_col: "ds", value_col: "y"}).dropna()
        prophet_df["ds"] = pd.to_datetime(prophet_df["ds"], errors="coerce")
        freq = "D"
    else:
        # Use daily frequency from today
        prophet_df = pd.DataFrame({
            "ds": pd.date_range(start="2020-01-01", periods=len(df), freq="D"),
            "y": df[value_col].values,
        }).dropna()
        freq = "D"

    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        interval_width=0.90,
        changepoint_prior_scale=0.1,
    )
    model.fit(prophet_df)
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(forecast["ds"]) + list(forecast["ds"])[::-1],
        y=list(forecast["yhat_upper"]) + list(forecast["yhat_lower"])[::-1],
        fill="toself", fillcolor="rgba(0,212,255,0.12)",
        line=dict(color="rgba(0,0,0,0)"), name="90% CI",
    ))
    fig.add_trace(go.Scatter(
        x=forecast["ds"], y=forecast["yhat"],
        mode="lines", line=dict(color="#00d4ff", width=2), name="Forecast",
    ))
    fig.add_trace(go.Scatter(
        x=prophet_df["ds"], y=prophet_df["y"],
        mode="markers+lines",
        marker=dict(color="#ff6b6b", size=4),
        line=dict(color="#ff6b6b", dash="dot", width=1),
        name="Actual",
    ))
    fig = _highlight_anomaly_zones(fig, forecast, "ds", "yhat")
    fig.update_layout(
        title=f"Prophet Forecast – {value_col} ({periods} steps)",
        xaxis_title="Time", yaxis_title=value_col,
        template="plotly_dark", legend=dict(orientation="h"),
    )
    return forecast, fig


# ─── LSTM ────────────────────────────────────────────────────────────────────

def _make_sequences(data: np.ndarray, lookback: int = 5):
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i: i + lookback])
        y.append(data[i + lookback])
    return np.array(X), np.array(y)


def forecast_lstm(
    df: pd.DataFrame,
    value_col: str,
    periods: int = 10,
    lookback: int = 5,
    epochs: int = 80,
) -> tuple:
    """
    LSTM time-series forecast.
    Returns (forecast_df, fig).
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
        from sklearn.preprocessing import MinMaxScaler
    except ImportError:
        raise ImportError("Install tensorflow: pip install tensorflow")

    series = df[value_col].dropna().values.reshape(-1, 1)
    if len(series) < lookback + 2:
        raise ValueError(f"Not enough data for LSTM (need >{lookback + 2} rows).")

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series)

    X, y = _make_sequences(scaled, lookback)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    tf.random.set_seed(42)
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    es = EarlyStopping(monitor="loss", patience=12, restore_best_weights=True)
    model.fit(X, y, epochs=epochs, batch_size=16, callbacks=[es], verbose=0)

    # Auto-regressive forecast
    last_seq = list(scaled[-lookback:].flatten())
    preds_scaled = []
    for _ in range(periods):
        seq = np.array(last_seq[-lookback:]).reshape(1, lookback, 1)
        p = model.predict(seq, verbose=0)[0][0]
        preds_scaled.append(p)
        last_seq.append(p)

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    x_hist = list(range(len(series)))
    x_fore = list(range(len(series), len(series) + periods))

    forecast_df = pd.DataFrame({"step": x_fore, "forecast": preds})

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_hist, y=series.flatten(),
        mode="lines", line=dict(color="#ff6b6b", dash="dot"),
        name="Historical",
    ))
    fig.add_trace(go.Scatter(
        x=x_fore, y=preds,
        mode="lines+markers", line=dict(color="#ffd166", width=2),
        marker=dict(size=6), name="LSTM Forecast",
    ))
    fig.add_vline(x=len(series), line_dash="dash", line_color="white",
                  annotation_text="Forecast Start")
    fig = _highlight_anomaly_zones(fig, forecast_df, "step", "forecast")
    fig.update_layout(
        title=f"LSTM Forecast – {value_col} ({periods} steps)",
        xaxis_title="Step", yaxis_title=value_col,
        template="plotly_dark", legend=dict(orientation="h"),
    )
    return forecast_df, fig
