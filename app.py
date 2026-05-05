"""
app.py
Main Streamlit entry point for the AI Anomaly Detection & Predictive Intelligence App.
Run: streamlit run app.py
"""

import os
import sys
import logging
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

# ─── Logging ────────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    handlers=[
        logging.FileHandler("logs/app.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AnomalyAI — Detection Engine",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS — Terminal/Cyberpunk Aesthetic ─────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;700&family=Outfit:wght@300;400;600;700&display=swap');

:root {
    --bg:       #02050f;
    --bg2:      #060d1f;
    --bg3:      #0a1530;
    --card:     rgba(255,255,255,0.035);
    --border:   rgba(255,60,60,0.22);
    --red:      #ff3c3c;
    --red2:     #ff6b6b;
    --cyan:     #00ffe7;
    --amber:    #ffb830;
    --green:    #00ff9d;
    --text:     #ddeeff;
    --muted:    #667799;
}

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
    background: var(--bg);
    color: var(--text);
}
.stApp {
    background: radial-gradient(ellipse at 20% 0%, rgba(255,40,40,0.06) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 100%, rgba(0,255,231,0.04) 0%, transparent 60%),
                var(--bg);
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #02050f 0%, #04091a 100%);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── KPI Cards ── */
.kpi-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px 18px;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: transform .2s, border-color .2s, box-shadow .2s;
}
.kpi-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--red), var(--amber));
}
.kpi-card::after {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(circle at 50% 0%, rgba(255,60,60,0.06), transparent 70%);
}
.kpi-card:hover {
    transform: translateY(-4px);
    border-color: var(--red);
    box-shadow: 0 0 30px rgba(255,60,60,0.15);
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: .68rem; text-transform: uppercase;
    letter-spacing: .15em; color: var(--muted);
    margin-bottom: 10px;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(135deg, var(--red), var(--amber));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}
.kpi-value.green {
    background: linear-gradient(135deg, var(--green), var(--cyan));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}
.kpi-sub { font-size: .76rem; color: var(--muted); margin-top: 6px; }

/* ── Section headers ── */
.sec-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: .95rem; font-weight: 700;
    color: var(--red);
    border-left: 3px solid var(--red);
    padding: 4px 0 4px 12px;
    margin: 28px 0 16px;
    letter-spacing: .06em;
    text-transform: uppercase;
}

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, rgba(255,40,40,0.07) 0%, rgba(0,255,231,0.04) 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 34px 40px;
    margin-bottom: 28px;
    position: relative; overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; top: -50%; left: -20%;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(255,60,60,0.12), transparent 70%);
    pointer-events: none;
}
.hero h1 {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.85rem; font-weight: 700; margin: 0 0 8px;
    background: linear-gradient(135deg, var(--red) 20%, var(--amber) 80%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero p { color: var(--muted); font-size: .9rem; margin: 0; }

/* ── Insight cards ── */
.insight-card {
    background: rgba(255,60,60,0.05);
    border: 1px solid rgba(255,60,60,0.18);
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 10px;
    font-size: .88rem; line-height: 1.65;
}

/* ── Alert badge ── */
.alert-anomaly {
    background: rgba(255,60,60,0.12);
    border: 1px solid var(--red);
    color: var(--red);
    border-radius: 8px; padding: 6px 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: .85rem; font-weight: 700;
    display: inline-block; letter-spacing: .08em;
}
.alert-normal {
    background: rgba(0,255,157,0.08);
    border: 1px solid var(--green);
    color: var(--green);
    border-radius: 8px; padding: 6px 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: .85rem; font-weight: 700;
    display: inline-block; letter-spacing: .08em;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--red), #cc0000);
    color: #fff; font-weight: 700; border: none;
    border-radius: 8px; padding: 10px 28px;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: .06em; transition: opacity .2s, transform .15s;
}
.stButton > button:hover { opacity: .85; transform: translateY(-1px); }

/* ── Inputs ── */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: var(--bg3) !important;
    border-color: var(--border) !important;
    border-radius: 6px !important;
    color: var(--text) !important;
}
.stSlider > div { padding: 0 4px; }

/* ── Divider ── */
hr.div { border: none; border-top: 1px solid var(--border); margin: 20px 0; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─── Source imports ──────────────────────────────────────────────────────────
from src.data_loader import load_data, auto_detect_columns, get_dataset_summary
from src.preprocessing import full_preprocess
from src.feature_engineering import build_features
from src.anomaly_detection import (
    IsoForestDetector, OneClassSVMDetector, AutoencoderDetector,
    add_anomaly_scores_to_df, classify_risk,
)
from src.train_models import train_supervised, load_supervised_model, select_best_supervised
from src.evaluate import (
    compute_metrics, compare_supervised_models, plot_confusion_matrix,
    plot_roc_curve, plot_feature_importance, plot_model_comparison_bar,
)
from src.predict import predict_single, predict_batch, get_risk_level
from src.forecasting import forecast_prophet, forecast_lstm
from src.insights import (
    compute_correlation, plot_correlation_heatmap, plot_feature_distribution,
    plot_anomaly_scatter, plot_asi_over_time, generate_text_insights, cluster_anomalies,
)
from src.export import to_csv_bytes, generate_anomaly_report_pdf


# ─── Cached loaders ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _load_pipeline():
    raw = load_data()
    col_info = auto_detect_columns(raw)
    clean, feature_cols, scaler = full_preprocess(raw, col_info)
    featured, all_feat_cols = build_features(clean, feature_cols)
    summary = get_dataset_summary(raw, col_info)
    return raw, clean, featured, feature_cols, all_feat_cols, col_info, summary


@st.cache_resource(show_spinner=False)
def _train_unsupervised(X_array, contamination):
    iso = IsoForestDetector(contamination=contamination)
    iso.fit(X_array)
    iso.save()
    ocsvm = OneClassSVMDetector(nu=contamination)
    ocsvm.fit(X_array)
    ocsvm.save()
    return {"Isolation Forest": iso, "One-Class SVM": ocsvm}


# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:20px 0 14px;">
        <div style="font-family:'JetBrains Mono',monospace;font-size:1.4rem;
             background:linear-gradient(135deg,#ff3c3c,#ffb830);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent;
             background-clip:text;font-weight:700;letter-spacing:.06em;">ANOMALY·AI</div>
        <div style="color:#667799;font-size:.68rem;letter-spacing:.18em;margin-top:3px;">
            DETECTION ENGINE v2.0
        </div>
    </div>
    <hr style="border:none;border-top:1px solid rgba(255,60,60,0.2);margin:0 0 14px;">
    """, unsafe_allow_html=True)

    page = st.radio(
        "nav", [
            "📊 Dashboard",
            "🚨 Anomaly Detection",
            "🔮 Prediction",
            "📉 Forecast",
            "🧠 Insights",
            "📈 Model Performance",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border:none;border-top:1px solid rgba(255,60,60,0.18);margin:16px 0;'>", unsafe_allow_html=True)
    contamination = st.slider("Contamination Rate", 0.01, 0.20, 0.05, 0.01,
                               help="Expected fraction of anomalies in the dataset")
    st.markdown(f"<div style='color:#667799;font-size:.72rem;text-align:center;'>{contamination*100:.0f}% anomaly assumption</div>", unsafe_allow_html=True)


# ─── Load data ───────────────────────────────────────────────────────────────
try:
    with st.spinner("Initialising pipeline …"):
        raw, clean, featured, feature_cols, all_feat_cols, col_info, summary = _load_pipeline()
    DATA_OK = True
except FileNotFoundError as _fe:
    DATA_OK = False
    _fe_msg = str(_fe)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Dashboard
# ─────────────────────────────────────────────────────────────────────────────
if page == "📊 Dashboard":
    st.markdown("""
    <div class="hero">
        <h1>// ANOMALY DETECTION ENGINE</h1>
        <p>Real-time unsupervised & supervised anomaly detection · ASI scoring · Prophet + LSTM forecasting</p>
    </div>
    """, unsafe_allow_html=True)

    if not DATA_OK:
        st.error(_fe_msg)
        st.stop()

    # Run unsupervised detection for dashboard metrics
    X = featured[[c for c in all_feat_cols if c in featured.columns]].fillna(0).values
    detectors = _train_unsupervised(X, contamination)
    iso = detectors["Isolation Forest"]
    preds = iso.predict(X)
    scores = iso.score_samples(X)

    total = len(featured)
    n_anoms = int(preds.sum())
    anom_rate = round(n_anoms / total * 100, 2)
    target_col = col_info.get("target_col")

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val, sub, green in [
        (c1, "Total Records",   f"{total:,}",      "samples loaded",          False),
        (c2, "Anomalies Found", f"{n_anoms:,}",    "Isolation Forest (IF)",   False),
        (c3, "Anomaly Rate",    f"{anom_rate}%",   f"contamination={contamination}", False),
        (c4, "Features Used",  f"{len(all_feat_cols)}", "incl. engineered",   True),
    ]:
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value {'green' if green else ''}">{val}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="sec-header">ASI — Anomaly Score Index Over Time</div>', unsafe_allow_html=True)
    asi_fig = plot_asi_over_time(featured)
    if asi_fig:
        st.plotly_chart(asi_fig, use_container_width=True)

    # Time-series trend + anomaly highlights
    st.markdown('<div class="sec-header">Feature Time-Series with Anomaly Highlights</div>', unsafe_allow_html=True)
    selected_feat = st.selectbox("Feature", feature_cols[:10], key="dash_feat")
    fig_ts = go.Figure()
    x_axis = list(range(len(featured)))
    y_vals = featured[selected_feat].values

    normal_idx = np.where(preds == 0)[0]
    anom_idx = np.where(preds == 1)[0]

    fig_ts.add_trace(go.Scatter(
        x=normal_idx, y=y_vals[normal_idx], mode="markers",
        marker=dict(color="#00ff9d", size=3, opacity=0.5), name="Normal",
    ))
    fig_ts.add_trace(go.Scatter(
        x=anom_idx, y=y_vals[anom_idx], mode="markers",
        marker=dict(color="#ff3c3c", size=7, symbol="x"), name="Anomaly",
    ))
    fig_ts.update_layout(
        title=f"{selected_feat} — Normal vs Anomaly Points",
        xaxis_title="Sample Index", yaxis_title=selected_feat,
        template="plotly_dark",
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="sec-header">Feature Distribution</div>', unsafe_allow_html=True)
        st.plotly_chart(
            plot_feature_distribution(featured, feature_cols[:6], target_col),
            use_container_width=True,
        )
    with col_b:
        st.markdown('<div class="sec-header">Correlation Heatmap</div>', unsafe_allow_html=True)
        corr = compute_correlation(featured, feature_cols[:12])
        st.plotly_chart(plot_correlation_heatmap(corr), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Anomaly Detection
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🚨 Anomaly Detection":
    st.markdown('<div class="hero"><h1>// ANOMALY DETECTION</h1><p>Isolation Forest · One-Class SVM · Autoencoder — unsupervised ensemble</p></div>', unsafe_allow_html=True)
    if not DATA_OK: st.error(_fe_msg); st.stop()

    X = featured[[c for c in all_feat_cols if c in featured.columns]].fillna(0).values
    detectors = _train_unsupervised(X, contamination)

    detector_name = st.selectbox("Detector", list(detectors.keys()))
    run_ae = st.checkbox("Also run Autoencoder (slower — requires TensorFlow)", value=False)

    results_df = featured.copy()
    det = detectors[detector_name]
    results_df = add_anomaly_scores_to_df(results_df, X, det, detector_name)

    if run_ae:
        with st.spinner("Training Autoencoder …"):
            ae = AutoencoderDetector(epochs=60)
            ae.fit(X)
            ae.save()
            results_df = add_anomaly_scores_to_df(results_df, X, ae, "Autoencoder")

    pred_col = f"{detector_name}_Anomaly"
    score_col = f"{detector_name}_Score"

    n_det = int(results_df[pred_col].sum())
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="kpi-card"><div class="kpi-label">Detector</div><div class="kpi-value" style="font-size:1.1rem">{detector_name}</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="kpi-card"><div class="kpi-label">Anomalies Flagged</div><div class="kpi-value">{n_det:,}</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="kpi-card"><div class="kpi-label">Rate</div><div class="kpi-value">{n_det/len(results_df)*100:.1f}%</div></div>', unsafe_allow_html=True)

    # Score histogram
    st.markdown('<div class="sec-header">Anomaly Score Distribution</div>', unsafe_allow_html=True)
    fig_hist = px.histogram(
        results_df, x=score_col, color=pred_col.replace("_Anomaly", "_Anomaly"),
        nbins=60, template="plotly_dark",
        color_discrete_map={0: "#00ff9d", 1: "#ff3c3c"},
        title=f"Anomaly Score Distribution — {detector_name}",
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    # Scatter if 2+ features
    if len(feature_cols) >= 2:
        st.markdown('<div class="sec-header">Anomaly Scatter Plot</div>', unsafe_allow_html=True)
        fc1, fc2 = st.columns(2)
        with fc1:
            fx = st.selectbox("X Feature", feature_cols, index=0, key="ax")
        with fc2:
            fy = st.selectbox("Y Feature", feature_cols, index=min(1, len(feature_cols)-1), key="ay")
        st.plotly_chart(
            plot_anomaly_scatter(results_df, fx, fy, pred_col),
            use_container_width=True,
        )

    # Anomaly table + download
    st.markdown('<div class="sec-header">Flagged Anomaly Records</div>', unsafe_allow_html=True)
    anomaly_rows = results_df[results_df[pred_col] == 1]
    st.dataframe(anomaly_rows.head(100), use_container_width=True)
    st.download_button(
        "📥 Download Anomaly CSV",
        to_csv_bytes(anomaly_rows),
        "anomalies.csv", "text/csv",
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Prediction
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔮 Prediction":
    st.markdown('<div class="hero"><h1>// PREDICTION MODULE</h1><p>Supervised classification — single record or batch CSV upload</p></div>', unsafe_allow_html=True)
    if not DATA_OK: st.error(_fe_msg); st.stop()

    target_col = col_info.get("target_col")
    mode = st.radio("Mode", ["Single Record", "Batch Upload"], horizontal=True)

    # ── Train supervised if labels exist ────────────────────────────────────
    if target_col and target_col in featured.columns:
        if "sup_results" not in st.session_state:
            if st.button("🚀 Train Supervised Models"):
                from sklearn.model_selection import train_test_split
                X = featured[[c for c in all_feat_cols if c in featured.columns]].fillna(0).values
                y = featured[target_col].values.astype(int)
                X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
                with st.spinner("Training Logistic Regression, Random Forest, XGBoost …"):
                    results = train_supervised(X_tr, y_tr)
                st.session_state["sup_results"] = results
                st.session_state["X_te"] = X_te
                st.session_state["y_te"] = y_te
                st.success("✅ Supervised models trained.")
        else:
            st.success("✅ Models ready.")
    else:
        st.info("ℹ️ No label column detected — supervised prediction unavailable. Using Isolation Forest score.")

    if mode == "Single Record":
        st.markdown('<div class="sec-header">Enter Feature Values</div>', unsafe_allow_html=True)
        n_cols = 3
        feat_vals = {}
        cols_ui = st.columns(n_cols)
        for i, feat in enumerate(feature_cols[:12]):
            with cols_ui[i % n_cols]:
                f_min = float(featured[feat].min())
                f_max = float(featured[feat].max())
                f_mean = float(featured[feat].mean())
                feat_vals[feat] = st.number_input(feat, min_value=f_min-abs(f_min), max_value=f_max+abs(f_max), value=f_mean, key=f"inp_{feat}")

        if st.button("🔮 Predict"):
            # Use ISO score if no supervised model
            X = featured[[c for c in all_feat_cols if c in featured.columns]].fillna(0).values
            iso_det = IsoForestDetector(contamination=contamination)
            iso_det.fit(X)

            # Build full feature vector with engineered cols set to mean
            full_vec = {c: float(featured[c].mean()) for c in all_feat_cols if c in featured.columns}
            full_vec.update(feat_vals)

            if "sup_results" in st.session_state:
                best_name, best_model = select_best_supervised(st.session_state["sup_results"])
                feat_for_pred = [c for c in all_feat_cols if c in featured.columns]
                res = predict_single(best_model, full_vec, feat_for_pred)
                anom_prob = res["anomaly_probability"]
                label = res["label"]
                conf = res["confidence"]
                model_used = best_name
            else:
                row_arr = np.array([[full_vec.get(c, 0.0) for c in all_feat_cols if c in featured.columns]])
                score = float(iso_det.score_samples(row_arr)[0])
                pct95 = float(np.percentile(iso_det.score_samples(X), 95))
                anom_prob = min(score / (pct95 + 1e-8) * 100, 100)
                pred_int = int(score > pct95 * 0.8)
                label = "🚨 ANOMALY" if pred_int else "✅ Normal"
                conf = round(abs(anom_prob - 50) + 50, 1)
                model_used = "Isolation Forest"

            risk = get_risk_level(anom_prob)
            r1, r2, r3, r4 = st.columns(4)
            r1.markdown(f'<div class="kpi-card"><div class="kpi-label">Prediction</div><div class="kpi-value" style="font-size:1.1rem">{label}</div></div>', unsafe_allow_html=True)
            r2.markdown(f'<div class="kpi-card"><div class="kpi-label">Anomaly Probability</div><div class="kpi-value">{anom_prob:.1f}%</div></div>', unsafe_allow_html=True)
            r3.markdown(f'<div class="kpi-card"><div class="kpi-label">Confidence</div><div class="kpi-value green">{conf:.0f}%</div></div>', unsafe_allow_html=True)
            r4.markdown(f'<div class="kpi-card"><div class="kpi-label">Risk Level</div><div class="kpi-value" style="font-size:1.1rem">{risk}</div><div class="kpi-sub">{model_used}</div></div>', unsafe_allow_html=True)

    else:  # Batch Upload
        st.markdown('<div class="sec-header">Upload CSV for Batch Prediction</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            batch_df = pd.read_csv(uploaded)
            st.write(f"Loaded {len(batch_df)} rows.")
            if "sup_results" in st.session_state:
                _, best_model = select_best_supervised(st.session_state["sup_results"])
                feat_for_pred = [c for c in all_feat_cols if c in featured.columns]
                out_df = predict_batch(best_model, batch_df, feat_for_pred)
                st.dataframe(out_df, use_container_width=True)
                st.download_button("📥 Download Predictions", to_csv_bytes(out_df), "batch_predictions.csv", "text/csv")
            else:
                st.warning("Train supervised models first, or use single-record mode with Isolation Forest.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Forecast
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📉 Forecast":
    st.markdown('<div class="hero"><h1>// FORECAST ENGINE</h1><p>Facebook Prophet · LSTM — future trend prediction with anomaly zone detection</p></div>', unsafe_allow_html=True)
    if not DATA_OK: st.error(_fe_msg); st.stop()

    col1, col2, col3 = st.columns(3)
    with col1:
        fc_feat = st.selectbox("Feature to forecast", feature_cols)
    with col2:
        periods = st.slider("Steps ahead", 5, 20, 10)
    with col3:
        engine = st.selectbox("Engine", ["Prophet", "LSTM", "Both"])

    ts_col = col_info.get("timestamp_col")

    if st.button("📈 Run Forecast"):
        if engine in ["Prophet", "Both"]:
            st.markdown('<div class="sec-header">Prophet Forecast</div>', unsafe_allow_html=True)
            with st.spinner("Running Prophet …"):
                try:
                    _, fig_p = forecast_prophet(featured, fc_feat, periods, ts_col)
                    st.plotly_chart(fig_p, use_container_width=True)
                except Exception as e:
                    st.error(f"Prophet error: {e}")

        if engine in ["LSTM", "Both"]:
            st.markdown('<div class="sec-header">LSTM Forecast</div>', unsafe_allow_html=True)
            with st.spinner("Training LSTM (may take ~60 s) …"):
                try:
                    lstm_df, fig_l = forecast_lstm(featured, fc_feat, periods)
                    st.plotly_chart(fig_l, use_container_width=True)
                    st.download_button("📥 LSTM Forecast CSV", to_csv_bytes(lstm_df), f"lstm_forecast_{fc_feat}.csv", "text/csv")
                except Exception as e:
                    st.error(f"LSTM error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Insights
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🧠 Insights":
    st.markdown('<div class="hero"><h1>// INSIGHT ENGINE</h1><p>Auto-generated insights from correlation · ASI · anomaly clustering · feature analysis</p></div>', unsafe_allow_html=True)
    if not DATA_OK: st.error(_fe_msg); st.stop()

    corr = compute_correlation(featured, feature_cols[:15])
    target_col = col_info.get("target_col")
    insights = generate_text_insights(featured, feature_cols, corr, target_col)

    st.markdown('<div class="sec-header">AI-Generated Insights</div>', unsafe_allow_html=True)
    for ins in insights:
        st.markdown(f'<div class="insight-card">{ins}</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="sec-header">ASI Over Time</div>', unsafe_allow_html=True)
        asi_fig = plot_asi_over_time(featured)
        if asi_fig:
            st.plotly_chart(asi_fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="sec-header">Correlation Matrix</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_correlation_heatmap(corr), use_container_width=True)

    # Anomaly clustering
    st.markdown('<div class="sec-header">Anomaly Clustering (K-Means)</div>', unsafe_allow_html=True)
    X = featured[[c for c in all_feat_cols if c in featured.columns]].fillna(0).values
    iso = IsoForestDetector(contamination=contamination)
    iso.fit(X)
    preds = iso.predict(X)
    anom_df = featured[preds == 1].copy()
    if len(anom_df) >= 3:
        n_clust = st.slider("Number of clusters", 2, min(8, len(anom_df)), 3)
        clustered = cluster_anomalies(anom_df, feature_cols, n_clust)
        if len(feature_cols) >= 2:
            fig_cl = px.scatter(
                clustered, x=feature_cols[0], y=feature_cols[1],
                color="Anomaly_Cluster", template="plotly_dark",
                title="Anomaly Clusters", color_continuous_scale="Inferno",
            )
            st.plotly_chart(fig_cl, use_container_width=True)

    # PDF report
    st.markdown('<div class="sec-header">Export Report</div>', unsafe_allow_html=True)
    if st.button("📄 Generate PDF Report"):
        pdf_bytes = generate_anomaly_report_pdf(
            summary=summary,
            metrics={},
            insights=insights,
            anomaly_df=anom_df.head(20) if len(anom_df) else None,
        )
        st.download_button("📥 Download PDF", pdf_bytes, "anomaly_report.pdf", "application/pdf")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Model Performance
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📈 Model Performance":
    st.markdown('<div class="hero"><h1>// MODEL PERFORMANCE</h1><p>Accuracy · Precision · Recall · F1 · ROC-AUC · Confusion Matrix · Feature Importance</p></div>', unsafe_allow_html=True)
    if not DATA_OK: st.error(_fe_msg); st.stop()

    target_col = col_info.get("target_col")

    if not target_col:
        st.warning("⚠️ No label column detected. Supervised metrics require a binary target column (0=Normal, 1=Anomaly).")
        st.info("Unsupervised detectors (Isolation Forest, One-Class SVM) do not have traditional classification metrics. Train supervised models if labels are available.")
    else:
        if "sup_results" not in st.session_state:
            st.warning("⚠️ Supervised models not trained yet. Go to 🔮 Prediction and train first.")
        else:
            results = st.session_state["sup_results"]
            X_te = st.session_state["X_te"]
            y_te = st.session_state["y_te"]

            feat_list = [c for c in all_feat_cols if c in featured.columns]

            cmp_df = compare_supervised_models(results, X_te, y_te)
            st.markdown('<div class="sec-header">Model Comparison</div>', unsafe_allow_html=True)
            st.dataframe(cmp_df.style.highlight_max(subset=["F1 Score", "ROC-AUC"], color="#06d6a010")
                                      .highlight_min(subset=["F1 Score"], color="#ff3c3c10"),
                         use_container_width=True)
            st.plotly_chart(plot_model_comparison_bar(cmp_df), use_container_width=True)

            st.markdown('<div class="sec-header">Deep-Dive Analysis</div>', unsafe_allow_html=True)
            model_choice = st.selectbox("Select Model", list(results.keys()))
            model = results[model_choice]["model"]
            y_pred = model.predict(X_te)
            y_prob = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else None

            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(plot_confusion_matrix(y_te, y_pred), use_container_width=True)
            with col2:
                if y_prob is not None:
                    st.plotly_chart(plot_roc_curve(y_te, y_prob, model_choice), use_container_width=True)

            fi_fig = plot_feature_importance(model, feat_list, model_choice)
            if fi_fig:
                st.plotly_chart(fi_fig, use_container_width=True)

            # Per-model metrics cards
            metrics = compute_metrics(y_te, y_pred, y_prob)
            st.markdown('<div class="sec-header">Metrics</div>', unsafe_allow_html=True)
            m_cols = st.columns(len(metrics))
            for (mk, mv), mc in zip(metrics.items(), m_cols):
                mc.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-label">{mk}</div>
                    <div class="kpi-value green">{mv}</div>
                </div>
                """, unsafe_allow_html=True)
