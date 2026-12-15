"""
models.py
=========
Machine-learning utilities for the Football Analytics project.

Supports training, evaluating, and predicting with scikit-learn classifiers.
"""

import logging
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import (
    classification_report, roc_auc_score, accuracy_score,
    f1_score, precision_score, recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ── Default feature list (kept in sync with the training notebook) ─────────────
DEFAULT_FEATURES = [
    "attack_norm", "defense_norm", "gk_norm", "discipline_norm", "passing_norm",
    "possession", "shots_on_target_pct", "goals_per90", "assists_per90",
    "gk_save_pct", "fouls", "interceptions",
]


# ── Public API ─────────────────────────────────────────────────────────────────

def prepare_features(
    df: pd.DataFrame,
    feature_cols: List[str] | None = None,
    target_col: str = "high_performer",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract feature matrix *X* and target vector *y*.

    If ``high_performer`` is not present in *df*, it is derived as::

        high_performer = 1  if  points_per_game >= 1.5  else  0

    Parameters
    ----------
    df : pd.DataFrame
        Featured football DataFrame.
    feature_cols : list of str, optional
        Columns to use as features. Defaults to :data:`DEFAULT_FEATURES`.
    target_col : str
        Name of the binary target column.

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    feature_cols = feature_cols or DEFAULT_FEATURES
    feature_cols = [c for c in feature_cols if c in df.columns]

    if target_col not in df.columns:
        if "points_per_game" not in df.columns:
            raise ValueError(
                "Neither 'high_performer' nor 'points_per_game' found in DataFrame."
            )
        df = df.copy()
        df[target_col] = (df["points_per_game"] >= 1.5).astype(int)
        logger.info("Created binary target 'high_performer' from 'points_per_game'.")

    X = df[feature_cols].fillna(0)
    y = df[target_col].astype(int)
    logger.debug("X shape: %s  |  y distribution:\n%s", X.shape, y.value_counts().to_string())
    return X, y


def train_models(
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = 5,
) -> Tuple[Any, Dict[str, Dict]]:
    """Train Logistic Regression, Random Forest, and GradientBoosting.

    Selects the best model based on cross-validated weighted F1-score.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Binary target.
    cv_folds : int
        Number of stratified CV folds.

    Returns
    -------
    best_model : fitted sklearn estimator
    results : dict mapping model name → metrics dict
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)


    try:
        from xgboost import XGBClassifier
        boosting_model = XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            eval_metric="logloss", random_state=42,
        )
        boosting_name = "XGBoost"
    except ImportError:
        boosting_model = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, random_state=42
        )
        boosting_name = "GradientBoosting"

    candidates = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
        boosting_name:         boosting_model,
    }

    results: Dict[str, Dict] = {}
    best_name, best_score, best_model = None, -1.0, None

    for name, model in candidates.items():
        scores = cross_validate(model, X, y, cv=cv,
                                scoring=["accuracy", "f1_weighted", "roc_auc"])
        acc = scores["test_accuracy"].mean()
        f1 = scores["test_f1_weighted"].mean()
        roc = scores["test_roc_auc"].mean()
        model.fit(X, y)
        results[name] = {"cv_accuracy": acc, "cv_f1": f1, "cv_roc_auc": roc, "model": model}
        logger.info("%s  →  CV F1=%.4f  ACC=%.4f  AUC=%.4f", name, f1, acc, roc)

        if f1 > best_score:
            best_score, best_name, best_model = f1, name, model

    logger.info("Best model: %s (F1=%.4f)", best_name, best_score)
    return best_model, results


def evaluate_model(
    model: Any,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
) -> Dict[str, float]:
    """Compute classification metrics for a fitted *model*.

    Parameters
    ----------
    model : fitted sklearn estimator
    X : array-like  feature matrix
    y : array-like  true labels

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1, roc_auc
    """
    y_pred = model.predict(X)
    y_prob = (
        model.predict_proba(X)[:, 1]
        if hasattr(model, "predict_proba")
        else y_pred.astype(float)
    )
    return {
        "accuracy":  float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall":    float(recall_score(y, y_pred, zero_division=0)),
        "f1":        float(f1_score(y, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y, y_prob)),
    }


def predict_team(
    model: Any,
    features: Dict[str, float],
    feature_order: List[str] | None = None,
) -> Dict[str, float]:
    """Predict high-performer probability for a single team.

    Parameters
    ----------
    model : fitted sklearn estimator
    features : dict
        Mapping from feature name to value.
    feature_order : list of str, optional
        The exact column order used during training.

    Returns
    -------
    dict with keys:
        * ``prediction``  – 0 or 1
        * ``probability`` – float in [0, 1]
        * ``label``       – "High Performer" or "Low Performer"
    """
    feature_order = feature_order or DEFAULT_FEATURES
    X = np.array([[features.get(f, 0.0) for f in feature_order]])
    pred = int(model.predict(X)[0])
    prob = (
        float(model.predict_proba(X)[0, 1])
        if hasattr(model, "predict_proba")
        else float(pred)
    )
    return {
        "prediction":  pred,
        "probability": round(prob, 4),
        "label":       "High Performer" if pred == 1 else "Low Performer",
    }
