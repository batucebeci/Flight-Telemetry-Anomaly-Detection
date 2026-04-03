"""SHAP-based explainability for tree and kernel detectors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .logger import get_logger
from .optional_deps import has, require


log = get_logger(__name__)


def is_available() -> bool:
    return has("shap")


def shap_values_for_estimator(
    estimator,
    feature_matrix: np.ndarray,
    feature_columns: list[str],
    max_background: int = 200,
) -> np.ndarray | None:
    """Return SHAP values (n_rows, n_features) or None if not applicable."""
    if not is_available():
        log.warning("shap not installed — skipping SHAP attribution")
        return None
    shap = require("shap")

    rng = np.random.default_rng(0)
    if len(feature_matrix) > max_background:
        idx = rng.choice(len(feature_matrix), size=max_background, replace=False)
        background = feature_matrix[idx]
    else:
        background = feature_matrix

    try:
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(feature_matrix, check_additivity=False)
    except Exception:
        try:
            explainer = shap.KernelExplainer(
                lambda x: -estimator.score_samples(x), background,
            )
            values = explainer.shap_values(feature_matrix[:max_background], nsamples=100)
            full = np.zeros((len(feature_matrix), feature_matrix.shape[1]))
            full[:len(values)] = values
            values = full
        except Exception as exc:
            log.warning("SHAP fallback failed: %s", exc)
            return None

    if isinstance(values, list):
        values = np.asarray(values[0] if len(values) else values)
    return np.asarray(values)


def shap_importance_table(
    estimator,
    feature_matrix: np.ndarray,
    feature_columns: list[str],
) -> pd.DataFrame:
    values = shap_values_for_estimator(estimator, feature_matrix, feature_columns)
    if values is None:
        return pd.DataFrame(columns=["feature", "mean_abs_shap"])
    mean_abs = np.abs(values).mean(axis=0)
    out = pd.DataFrame({"feature": feature_columns, "mean_abs_shap": mean_abs})
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def shap_top_contributors_per_row(
    estimator,
    feature_matrix: np.ndarray,
    df: pd.DataFrame,
    feature_columns: list[str],
    top_k: int = 3,
) -> pd.DataFrame:
    values = shap_values_for_estimator(estimator, feature_matrix, feature_columns)
    if values is None or "is_anomaly" not in df.columns:
        return pd.DataFrame(columns=["flight_id", "timestamp", "rank", "feature",
                                     "shap_value", "feature_value"])
    rows = []
    anomaly_idx = df.index[df["is_anomaly"] == 1]
    for idx in anomaly_idx:
        row_pos = df.index.get_loc(idx)
        contributions = values[row_pos]
        ranked = np.argsort(-np.abs(contributions))[:top_k]
        for rank, feat_idx in enumerate(ranked, start=1):
            rows.append({
                "flight_id": df.at[idx, "flight_id"] if "flight_id" in df.columns else "—",
                "timestamp": df.at[idx, "timestamp"] if "timestamp" in df.columns else None,
                "rank": rank,
                "feature": feature_columns[feat_idx],
                "shap_value": float(contributions[feat_idx]),
                "feature_value": float(feature_matrix[row_pos, feat_idx]),
            })
    return pd.DataFrame(rows)
