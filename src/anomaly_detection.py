"""Anomaly detection models for telemetry data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

from .config import CONFIG
from .logger import get_logger


log = get_logger(__name__)


ModelName = Literal[
    "Isolation Forest",
    "One-Class SVM",
    "Local Outlier Factor",
    "DBSCAN",
    "Autoencoder",
    "LSTM Autoencoder",
    "Transformer",
    "Ensemble",
]
SUPPORTED_MODELS: tuple[ModelName, ...] = (
    "Isolation Forest",
    "One-Class SVM",
    "Local Outlier Factor",
    "DBSCAN",
    "Autoencoder",
    "LSTM Autoencoder",
    "Transformer",
    "Ensemble",
)


@dataclass
class AnomalyResult:
    """Detection output augmented onto the input dataframe."""
    model_name: str
    df: pd.DataFrame                # original df + is_anomaly / anomaly_score / risk_level
    anomaly_count: int
    anomaly_ratio: float
    estimator: object | None = None     # fitted estimator (None for ensemble)
    feature_columns: list[str] | None = None
    train_meta: dict | None = None      # extra metadata (subsample idx, threshold, ...)


def _normalize_scores(raw: np.ndarray, invert: bool = True) -> np.ndarray:
    """Map raw model scores to a 0..1 anomaly intensity (1 = most anomalous).

    scikit-learn returns *higher = more normal* for IsolationForest /
    OneClassSVM / LOF. We invert (when ``invert=True``) and min-max scale.
    """
    raw = np.asarray(raw, dtype=float)
    values = -raw if invert else raw
    lo, hi = np.min(values), np.max(values)
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def _risk_level(score: float) -> str:
    if score >= CONFIG.risk.high_threshold:
        return "High"
    if score >= CONFIG.risk.medium_threshold:
        return "Medium"
    return "Low"


def _attach_results(
    df: pd.DataFrame,
    model_name: str,
    is_anomaly: np.ndarray,
    scores: np.ndarray,
    estimator: object | None = None,
    feature_columns: list[str] | None = None,
    train_meta: dict | None = None,
) -> AnomalyResult:
    out = df.copy()
    out["model_name"] = model_name
    out["anomaly_score"] = scores
    out["is_anomaly"] = is_anomaly.astype(int)
    out["risk_level"] = [_risk_level(s) for s in scores]
    count = int(out["is_anomaly"].sum())
    log.info("%s: %d anomalies (%.2f%%)", model_name, count, 100 * count / max(1, len(out)))
    return AnomalyResult(
        model_name=model_name,
        df=out,
        anomaly_count=count,
        anomaly_ratio=count / len(out) if len(out) else 0.0,
        estimator=estimator,
        feature_columns=feature_columns,
        train_meta=train_meta,
    )


def detect_isolation_forest(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    contamination: float | None = None,
    random_state: int | None = None,
    feature_columns: list[str] | None = None,
) -> AnomalyResult:
    contamination = contamination or CONFIG.models.contamination
    random_state = random_state or CONFIG.models.random_state
    model = IsolationForest(
        n_estimators=CONFIG.models.iforest_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(feature_matrix)
    raw = model.score_samples(feature_matrix)
    pred = model.predict(feature_matrix)  # 1 normal, -1 anomaly
    scores = _normalize_scores(raw)
    is_anomaly = (pred == -1).astype(int)
    return _attach_results(
        df, "Isolation Forest", is_anomaly, scores,
        estimator=model, feature_columns=feature_columns,
    )


def detect_one_class_svm(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    nu: float | None = None,
    kernel: str = "rbf",
    gamma: str | float = "scale",
    feature_columns: list[str] | None = None,
) -> AnomalyResult:
    nu = nu or CONFIG.models.contamination
    subsample_size = CONFIG.models.ocsvm_subsample
    sample_idx = None
    if len(feature_matrix) > subsample_size:
        rng = np.random.default_rng(CONFIG.models.random_state)
        sample_idx = rng.choice(len(feature_matrix), size=subsample_size, replace=False)
        train = feature_matrix[sample_idx]
        log.info("One-Class SVM: subsampled %d/%d rows for training",
                 subsample_size, len(feature_matrix))
    else:
        train = feature_matrix

    model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma,
                        cache_size=500, shrinking=True)
    model.fit(train)
    # decision_function returns the same ordering as score_samples but in one
    # call without re-routing through the predict path — single SV-kernel pass.
    raw = model.decision_function(feature_matrix)
    pred = np.where(raw < 0, -1, 1)
    scores = _normalize_scores(raw)
    is_anomaly = (pred == -1).astype(int)
    return _attach_results(
        df, "One-Class SVM", is_anomaly, scores,
        estimator=model, feature_columns=feature_columns,
        train_meta={"subsample_idx": sample_idx},
    )


def detect_local_outlier_factor(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    n_neighbors: int | None = None,
    contamination: float | None = None,
    feature_columns: list[str] | None = None,
) -> AnomalyResult:
    contamination = contamination or CONFIG.models.contamination
    n_neighbors = n_neighbors or CONFIG.models.lof_neighbors
    n_neighbors = min(n_neighbors, max(2, len(feature_matrix) - 1))
    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        n_jobs=-1,
    )
    pred = model.fit_predict(feature_matrix)
    raw = model.negative_outlier_factor_
    scores = _normalize_scores(raw)
    is_anomaly = (pred == -1).astype(int)
    return _attach_results(
        df, "Local Outlier Factor", is_anomaly, scores,
        estimator=model, feature_columns=feature_columns,
    )


def detect_dbscan(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    eps: float | None = None,
    min_samples: int | None = None,
    feature_columns: list[str] | None = None,
) -> AnomalyResult:
    """DBSCAN flags noise points (label == -1) as anomalies.

    Anomaly score is the distance from each point to its nearest core cluster
    centroid, min-max normalized.
    """
    eps = eps or CONFIG.models.dbscan_eps
    min_samples = min_samples or CONFIG.models.dbscan_min_samples
    model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = model.fit_predict(feature_matrix)
    is_anomaly = (labels == -1).astype(int)

    unique_clusters = [c for c in np.unique(labels) if c != -1]
    if unique_clusters:
        centroids = np.stack([
            feature_matrix[labels == c].mean(axis=0) for c in unique_clusters
        ])
        # pairwise_distances_argmin_min is O(n*k) with C-level vectorization,
        # vs. the previous O(n*k*d) broadcast that allocated a 3-D tensor.
        from sklearn.metrics import pairwise_distances_argmin_min
        _, dists = pairwise_distances_argmin_min(feature_matrix, centroids)
    else:
        dists = np.linalg.norm(feature_matrix - feature_matrix.mean(axis=0), axis=1)

    scores = _normalize_scores(dists, invert=False)
    return _attach_results(
        df, "DBSCAN", is_anomaly, scores,
        estimator=model, feature_columns=feature_columns,
        train_meta={"n_clusters": len(unique_clusters)},
    )


def detect_autoencoder(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    contamination: float | None = None,
    random_state: int | None = None,
    feature_columns: list[str] | None = None,
) -> AnomalyResult:
    """MLP autoencoder: anomaly = high reconstruction error.

    Uses ``MLPRegressor`` trained to map x → x. The encoder/decoder topology
    comes from ``CONFIG.models.autoencoder_hidden``. The contamination
    quantile of the reconstruction error becomes the decision threshold.
    """
    contamination = contamination or CONFIG.models.contamination
    random_state = random_state or CONFIG.models.random_state

    model = MLPRegressor(
        hidden_layer_sizes=CONFIG.models.autoencoder_hidden,
        activation="relu",
        solver="adam",
        learning_rate_init=CONFIG.models.autoencoder_lr,
        max_iter=CONFIG.models.autoencoder_epochs,
        batch_size=min(CONFIG.models.autoencoder_batch, max(1, len(feature_matrix))),
        random_state=random_state,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        tol=1e-4,
    )
    model.fit(feature_matrix, feature_matrix)
    reconstructed = model.predict(feature_matrix)
    errors = np.mean((feature_matrix - reconstructed) ** 2, axis=1)

    threshold = float(np.quantile(errors, 1 - contamination))
    is_anomaly = (errors >= threshold).astype(int)
    scores = _normalize_scores(errors, invert=False)
    return _attach_results(
        df, "Autoencoder", is_anomaly, scores,
        estimator=model, feature_columns=feature_columns,
        train_meta={"threshold": threshold, "loss_curve_tail": model.loss_curve_[-5:]},
    )


def detect_ensemble(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    contamination: float | None = None,
    feature_columns: list[str] | None = None,
) -> AnomalyResult:
    """Aggregate the five base detectors via mean score + majority vote."""
    contamination = contamination or CONFIG.models.contamination
    members = [
        detect_isolation_forest(df, feature_matrix, contamination=contamination,
                                feature_columns=feature_columns),
        detect_one_class_svm(df, feature_matrix, nu=contamination,
                             feature_columns=feature_columns),
        detect_local_outlier_factor(df, feature_matrix, contamination=contamination,
                                    feature_columns=feature_columns),
        detect_dbscan(df, feature_matrix, feature_columns=feature_columns),
        detect_autoencoder(df, feature_matrix, contamination=contamination,
                           feature_columns=feature_columns),
    ]
    scores = np.mean([r.df["anomaly_score"].to_numpy() for r in members], axis=0)
    votes = np.sum([r.df["is_anomaly"].to_numpy() for r in members], axis=0)
    is_anomaly = (votes >= (len(members) // 2 + 1)).astype(int)
    return _attach_results(
        df, "Ensemble", is_anomaly, scores,
        estimator=None, feature_columns=feature_columns,
        train_meta={"members": [r.model_name for r in members]},
    )


def _resolve_deep_detector(name: str):
    from . import deep_models
    if name == "LSTM Autoencoder":
        return deep_models.detect_lstm_autoencoder
    if name == "Transformer":
        return deep_models.detect_transformer
    raise ValueError(name)


_DETECTOR_MAP = {
    "Isolation Forest": detect_isolation_forest,
    "One-Class SVM": detect_one_class_svm,
    "Local Outlier Factor": detect_local_outlier_factor,
    "DBSCAN": detect_dbscan,
    "Autoencoder": detect_autoencoder,
    "Ensemble": detect_ensemble,
}


def run_model(
    name: ModelName,
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    feature_columns: list[str] | None = None,
    **kwargs,
) -> AnomalyResult:
    if name in ("LSTM Autoencoder", "Transformer"):
        return _resolve_deep_detector(name)(
            df, feature_matrix, feature_columns=feature_columns, **kwargs,
        )
    if name not in _DETECTOR_MAP:
        raise ValueError(f"Unknown model: {name}")
    return _DETECTOR_MAP[name](df, feature_matrix, feature_columns=feature_columns, **kwargs)
