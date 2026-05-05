"""
anomaly_detection.py
Unsupervised anomaly detection: Isolation Forest, One-Class SVM, Autoencoder.
Also provides score thresholding, risk classification, and reconstruction error.
"""

import logging
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ─── Isolation Forest ────────────────────────────────────────────────────────

class IsoForestDetector:
    def __init__(self, contamination: float = 0.05, n_estimators: int = 200, random_state: int = 42):
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
        self.contamination = contamination

    def fit(self, X: np.ndarray):
        self.model.fit(X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns 0 (normal) or 1 (anomaly)."""
        raw = self.model.predict(X)
        return np.where(raw == -1, 1, 0)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Higher score = more anomalous (negated decision function)."""
        return -self.model.score_samples(X)

    def save(self, name: str = "iso_forest"):
        joblib.dump(self.model, os.path.join(MODEL_DIR, f"{name}.pkl"))

    def load(self, name: str = "iso_forest"):
        self.model = joblib.load(os.path.join(MODEL_DIR, f"{name}.pkl"))
        return self


# ─── One-Class SVM ───────────────────────────────────────────────────────────

class OneClassSVMDetector:
    def __init__(self, nu: float = 0.05, kernel: str = "rbf", gamma: str = "scale"):
        self.model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)

    def fit(self, X: np.ndarray):
        self.model.fit(X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.model.predict(X)
        return np.where(raw == -1, 1, 0)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(X)

    def save(self, name: str = "ocsvm"):
        joblib.dump(self.model, os.path.join(MODEL_DIR, f"{name}.pkl"))

    def load(self, name: str = "ocsvm"):
        self.model = joblib.load(os.path.join(MODEL_DIR, f"{name}.pkl"))
        return self


# ─── Autoencoder ─────────────────────────────────────────────────────────────

class AutoencoderDetector:
    """
    Simple dense autoencoder.  Anomaly score = reconstruction error.
    """
    def __init__(self, encoding_dim: int = 8, epochs: int = 50, batch_size: int = 32, threshold_pct: float = 95.0):
        self.encoding_dim = encoding_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.threshold_pct = threshold_pct
        self.model = None
        self.threshold = None
        self.scaler = MinMaxScaler()

    def _build(self, input_dim: int):
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Model
            from tensorflow.keras.layers import Input, Dense
            from tensorflow.keras.callbacks import EarlyStopping
        except ImportError:
            raise ImportError("tensorflow is required for AutoencoderDetector.")

        tf.random.set_seed(42)
        inp = Input(shape=(input_dim,))
        x = Dense(max(self.encoding_dim * 2, 4), activation="relu")(inp)
        encoded = Dense(self.encoding_dim, activation="relu")(x)
        x = Dense(max(self.encoding_dim * 2, 4), activation="relu")(encoded)
        decoded = Dense(input_dim, activation="linear")(x)
        model = Model(inputs=inp, outputs=decoded)
        model.compile(optimizer="adam", loss="mse")
        return model

    def fit(self, X: np.ndarray):
        from tensorflow.keras.callbacks import EarlyStopping
        X_scaled = self.scaler.fit_transform(X)
        self.model = self._build(X_scaled.shape[1])
        es = EarlyStopping(monitor="loss", patience=10, restore_best_weights=True)
        self.model.fit(
            X_scaled, X_scaled,
            epochs=self.epochs, batch_size=self.batch_size,
            callbacks=[es], verbose=0,
        )
        # Set threshold from training reconstruction errors
        recon = self.model.predict(X_scaled, verbose=0)
        errors = np.mean(np.power(X_scaled - recon, 2), axis=1)
        self.threshold = np.percentile(errors, self.threshold_pct)
        logger.info("Autoencoder trained. Threshold (p%.0f): %.6f", self.threshold_pct, self.threshold)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        recon = self.model.predict(X_scaled, verbose=0)
        return np.mean(np.power(X_scaled - recon, 2), axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        errors = self.score_samples(X)
        return (errors > self.threshold).astype(int)

    def save(self, name: str = "autoencoder"):
        self.model.save(os.path.join(MODEL_DIR, f"{name}.keras"))
        joblib.dump({"scaler": self.scaler, "threshold": self.threshold},
                    os.path.join(MODEL_DIR, f"{name}_meta.pkl"))

    def load(self, name: str = "autoencoder"):
        from tensorflow.keras.models import load_model
        self.model = load_model(os.path.join(MODEL_DIR, f"{name}.keras"))
        meta = joblib.load(os.path.join(MODEL_DIR, f"{name}_meta.pkl"))
        self.scaler = meta["scaler"]
        self.threshold = meta["threshold"]
        return self


# ─── Unified detector registry ───────────────────────────────────────────────

DETECTORS = {
    "Isolation Forest": IsoForestDetector,
    "One-Class SVM": OneClassSVMDetector,
    "Autoencoder": AutoencoderDetector,
}


# ─── Risk classification ─────────────────────────────────────────────────────

def classify_risk(score: float, low: float, high: float) -> str:
    """Classify anomaly risk level given percentile thresholds."""
    if score < low:
        return "🟢 Low"
    elif score < high:
        return "🟡 Medium"
    else:
        return "🔴 High"


def add_anomaly_scores_to_df(
    df: pd.DataFrame,
    X: np.ndarray,
    detector,
    detector_name: str,
) -> pd.DataFrame:
    """Attach predictions and anomaly scores to the dataframe."""
    df = df.copy()
    preds = detector.predict(X)
    scores = detector.score_samples(X)
    # Normalise scores to [0, 1]
    s_min, s_max = scores.min(), scores.max()
    norm_scores = (scores - s_min) / (s_max - s_min + 1e-8)

    df[f"{detector_name}_Anomaly"] = preds
    df[f"{detector_name}_Score"] = norm_scores
    return df
