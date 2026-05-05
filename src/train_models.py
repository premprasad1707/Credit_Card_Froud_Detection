"""
train_models.py
Supervised anomaly classifiers: Logistic Regression, Random Forest, XGBoost.
Handles class imbalance via SMOTE + class_weight='balanced'.
"""

import logging
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

logger = logging.getLogger(__name__)
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# ─── SMOTE helper ───────────────────────────────────────────────────────────

def apply_smote(X: np.ndarray, y: np.ndarray) -> tuple:
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X, y)
        logger.info("SMOTE applied: %d → %d samples.", len(y), len(y_res))
        return X_res, y_res
    except ImportError:
        logger.warning("imbalanced-learn not available; skipping SMOTE.")
        return X, y


# ─── Model definitions ──────────────────────────────────────────────────────

def _get_models(class_weights: dict):
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=42,
            )),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            scale_pos_weight=class_weights.get("scale_pos_weight", 1),
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, verbosity=0,
        ),
    }


def _get_class_weights(y: np.ndarray) -> dict:
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    cw = dict(zip(classes, weights))
    # scale_pos_weight for XGBoost = n_negatives / n_positives
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    cw["scale_pos_weight"] = n_neg / max(n_pos, 1)
    return cw


# ─── Optuna XGBoost tuning ──────────────────────────────────────────────────

def _tune_xgboost(X, y, n_trials: int = 30) -> xgb.XGBClassifier:
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "scale_pos_weight": _get_class_weights(y)["scale_pos_weight"],
            "use_label_encoder": False,
            "eval_metric": "logloss",
            "verbosity": 0,
            "random_state": 42,
        }
        model = xgb.XGBClassifier(**params)
        score = cross_val_score(model, X, y, cv=SKF, scoring="f1", n_jobs=-1)
        return score.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    best = xgb.XGBClassifier(**study.best_params, use_label_encoder=False,
                               eval_metric="logloss", verbosity=0, random_state=42)
    logger.info("Optuna XGBoost best F1: %.4f", study.best_value)
    return best


# ─── Training entry point ───────────────────────────────────────────────────

def train_supervised(
    X_train: np.ndarray,
    y_train: np.ndarray,
    use_smote: bool = True,
    tune_xgb: bool = False,
) -> dict:
    """
    Trains Logistic Regression, Random Forest, XGBoost.
    Returns dict of {name: {"model": ..., "cv_f1": ...}}.
    """
    if use_smote:
        X_train, y_train = apply_smote(X_train, y_train)

    cw = _get_class_weights(y_train)
    models = _get_models(cw)

    if tune_xgb:
        logger.info("Tuning XGBoost …")
        models["XGBoost"] = _tune_xgboost(X_train, y_train)

    results = {}
    for name, model in models.items():
        logger.info("Training %s …", name)
        cv_scores = cross_val_score(model, X_train, y_train, cv=SKF, scoring="f1", n_jobs=-1)
        model.fit(X_train, y_train)
        results[name] = {"model": model, "cv_f1": cv_scores.mean()}
        safe = name.replace(" ", "_").lower()
        joblib.dump(model, os.path.join(MODEL_DIR, f"{safe}_supervised.pkl"))
        logger.info("  %s  CV F1: %.4f — saved.", name, cv_scores.mean())

    return results


def load_supervised_model(name: str):
    safe = name.replace(" ", "_").lower()
    path = os.path.join(MODEL_DIR, f"{safe}_supervised.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}. Train first.")
    return joblib.load(path)


def select_best_supervised(results: dict) -> tuple:
    best = max(results, key=lambda k: results[k]["cv_f1"])
    return best, results[best]["model"]
