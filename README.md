# 🚨 AnomalyAI — Advanced Predictive Intelligence Engine

AnomalyAI is a high-performance, full-stack anomaly detection suite designed for real-time intelligence and predictive analytics. Built with a futuristic **Cyberpunk/Terminal UI**, it leverages state-of-the-art machine learning algorithms to identify irregularities in complex datasets.

---

## 🚀 Core Capabilities

| Feature | Description |
| :--- | :--- |
| **📊 Intelligent Dashboard** | Live monitoring of KPIs, ASI (Anomaly Score Index) trends, and feature distributions. |
| **🚨 Hybrid Detection** | Ensemble detection using Isolation Forest, One-Class SVM, and Deep Learning Autoencoders. |
| **🔮 Predictive Modeling** | Supervised classification (XGBoost, Random Forest) for labeled historical data. |
| **📈 Forecasting** | Multi-variate time-series forecasting powered by Facebook Prophet and LSTM. |
| **🧠 Automated Insights** | AI-generated reasoning, K-Means anomaly clustering, and correlation mapping. |
| **📑 Intelligence Reports** | Instant export of anomaly findings to CSV and high-fidelity PDF reports. |

---

## 📁 Project Structure

```text
anomaly_app/
├── app.py                  # Streamlit Multi-page Application
├── src/
│   ├── data_loader.py      # Automated column detection & ingestion
│   ├── preprocessing.py    # Multi-stage cleaning & scaling
│   ├── feature_engineering.py # Lag, rolling, and ASI engineering
│   ├── anomaly_detection.py # Unsupervised ML models
│   ├── train_models.py     # Supervised training & optimization
│   ├── predict.py          # Real-time inference logic
│   ├── forecasting.py      # Prophet & LSTM integration
│   ├── insights.py         # Statistical analysis & NLP insights
│   └── export.py           # CSV & PDF generation
├── data/                   # Dataset repository
├── models/                 # Serialized model weights (.pkl, .keras)
├── requirements.txt        # Pinned dependency manifest
└── README.md               # System documentation
```

---

## ⚙️ Installation & Setup

This project uses **`uv`** for lightning-fast dependency management.

### 1. Initialize Environment
```powershell
# Create and activate virtual environment
uv venv
venv\Scripts\activate
```

### 2. Install Dependencies
```powershell
# Install pinned requirements
pip install -r requirements.txt
```

### 3. Data Acquisition
The system is optimized for the **Credit Card Fraud Detection** dataset. 
1. Ensure your dataset is named `anomaly_detection.csv`.
2. Place it in the `data/` directory.
3. *Note: A sample labeled dataset is provided by default.*

### 4. Launch Engine
```powershell
streamlit run app.py
```
Access the interface at: **http://localhost:8501**

---

## 🧠 ML Pipeline Architecture

1.  **Data Ingestion**: Automated schema inference and type coercion.
2.  **Engineering**: Generation of **ASI (Anomaly Score Index)**, rolling statistics, and time-lagged features.
3.  **Unsupervised Core**: Training of Isolation Forest and OCSVM to establish baseline normality.
4.  **Supervised Layer**: (Optional) Training XGBoost with **Optuna** hyperparameter tuning and **SMOTE** for class imbalance.
5.  **Forecasting Layer**: Hybrid Prophet/LSTM execution for trend extrapolation.

---

## 📈 Technology Stack

*   **UI/UX**: Streamlit (Cyberpunk Theme), Plotly Express
*   **Data Ops**: Pandas, NumPy, Scipy
*   **Machine Learning**: Scikit-Learn, XGBoost, PyOD
*   **Deep Learning**: TensorFlow, Keras (Autoencoders & LSTM)
*   **Forecasting**: Facebook Prophet
*   **Reporting**: FPDF2, Joblib

---

## 🛠️ Troubleshooting

*   **Pandas Errors**: Ensure you are using Pandas 2.0+ (specifically handled in `src/feature_engineering.py`).
*   **TensorFlow Memory**: High contamination rates with Autoencoders may require significant RAM for large datasets.
*   **Prophet Install**: If Prophet fails on Windows, ensure C++ build tools are installed.

---
*Developed for Advanced Agentic Coding by Antigravity.*
