"""Grid search hyperparameter tuning for anomaly detectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from . import anomaly_detection as ad
from .logger import get_logger


log = get_logger(__name__)


@dataclass
class TuningResult:
    model_name: str
    best_params: dict
    best_f1: float
    best_precision: float
    best_recall: float
    grid: pd.DataFrame


_DEFAULT_CONTAMINATION_GRID: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10)
_DEFAULT_LOF_NEIGHBORS: tuple[int, ...] = (10, 20, 35, 50)
_DEFAULT_DBSCAN_EPS: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.5, 5.0)


def _score(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    return (
        float(f1_score(y_true, y_pred, zero_division=0)),
        float(precision_score(y_true, y_pred, zero_division=0)),
        float(recall_score(y_true, y_pred, zero_division=0)),
    )


def tune_isolation_forest(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    y_true: np.ndarray,
    contamination_grid: Iterable[float] = _DEFAULT_CONTAMINATION_GRID,
) -> TuningResult:
    records = []
    for c in contamination_grid:
        result = ad.detect_isolation_forest(df, feature_matrix, contamination=c)
        f1, prec, rec = _score(y_true, result.df["is_anomaly"].to_numpy())
        records.append({"contamination": c, "f1": f1, "precision": prec, "recall": rec})
    grid = pd.DataFrame(records).sort_values("f1", ascending=False).reset_index(drop=True)
    top = grid.iloc[0]
    return TuningResult(
        model_name="Isolation Forest",
        best_params={"contamination": float(top["contamination"])},
        best_f1=float(top["f1"]),
        best_precision=float(top["precision"]),
        best_recall=float(top["recall"]),
        grid=grid,
    )


def tune_lof(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    y_true: np.ndarray,
    contamination_grid: Iterable[float] = _DEFAULT_CONTAMINATION_GRID,
    neighbors_grid: Iterable[int] = _DEFAULT_LOF_NEIGHBORS,
) -> TuningResult:
    records = []
    for c in contamination_grid:
        for k in neighbors_grid:
            result = ad.detect_local_outlier_factor(
                df, feature_matrix, contamination=c, n_neighbors=k
            )
            f1, prec, rec = _score(y_true, result.df["is_anomaly"].to_numpy())
            records.append({"contamination": c, "n_neighbors": k,
                            "f1": f1, "precision": prec, "recall": rec})
    grid = pd.DataFrame(records).sort_values("f1", ascending=False).reset_index(drop=True)
    top = grid.iloc[0]
    return TuningResult(
        model_name="Local Outlier Factor",
        best_params={
            "contamination": float(top["contamination"]),
            "n_neighbors": int(top["n_neighbors"]),
        },
        best_f1=float(top["f1"]),
        best_precision=float(top["precision"]),
        best_recall=float(top["recall"]),
        grid=grid,
    )


def tune_one_class_svm(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    y_true: np.ndarray,
    nu_grid: Iterable[float] = _DEFAULT_CONTAMINATION_GRID,
) -> TuningResult:
    records = []
    for nu in nu_grid:
        result = ad.detect_one_class_svm(df, feature_matrix, nu=nu)
        f1, prec, rec = _score(y_true, result.df["is_anomaly"].to_numpy())
        records.append({"nu": nu, "f1": f1, "precision": prec, "recall": rec})
    grid = pd.DataFrame(records).sort_values("f1", ascending=False).reset_index(drop=True)
    top = grid.iloc[0]
    return TuningResult(
        model_name="One-Class SVM",
        best_params={"nu": float(top["nu"])},
        best_f1=float(top["f1"]),
        best_precision=float(top["precision"]),
        best_recall=float(top["recall"]),
        grid=grid,
    )


def tune_dbscan(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    y_true: np.ndarray,
    eps_grid: Iterable[float] = _DEFAULT_DBSCAN_EPS,
    min_samples_grid: Iterable[int] = (3, 5, 10),
) -> TuningResult:
    records = []
    for eps in eps_grid:
        for ms in min_samples_grid:
            result = ad.detect_dbscan(df, feature_matrix, eps=eps, min_samples=ms)
            f1, prec, rec = _score(y_true, result.df["is_anomaly"].to_numpy())
            records.append({"eps": eps, "min_samples": ms,
                            "f1": f1, "precision": prec, "recall": rec})
    grid = pd.DataFrame(records).sort_values("f1", ascending=False).reset_index(drop=True)
    top = grid.iloc[0]
    return TuningResult(
        model_name="DBSCAN",
        best_params={"eps": float(top["eps"]), "min_samples": int(top["min_samples"])},
        best_f1=float(top["f1"]),
        best_precision=float(top["precision"]),
        best_recall=float(top["recall"]),
        grid=grid,
    )


_TUNERS = {
    "Isolation Forest": tune_isolation_forest,
    "Local Outlier Factor": tune_lof,
    "One-Class SVM": tune_one_class_svm,
    "DBSCAN": tune_dbscan,
}


def tune_all(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, TuningResult]:
    out: dict[str, TuningResult] = {}
    for name, tuner in _TUNERS.items():
        log.info("Tuning %s...", name)
        try:
            out[name] = tuner(df, feature_matrix, y_true)
        except Exception as exc:
            log.warning("Tuning failed for %s: %s", name, exc)
    return out


def summary_table(results: dict[str, TuningResult]) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        rows.append({
            "Model": name,
            "Best F1": round(r.best_f1, 4),
            "Best Precision": round(r.best_precision, 4),
            "Best Recall": round(r.best_recall, 4),
            "Best Params": r.best_params,
        })
    return pd.DataFrame(rows).sort_values("Best F1", ascending=False).reset_index(drop=True)
