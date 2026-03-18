"""Feature selection: variance threshold, mutual info, Boruta."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif

from .logger import get_logger
from .optional_deps import has, require


log = get_logger(__name__)


def variance_threshold_selection(
    feature_matrix: np.ndarray,
    feature_columns: list[str],
    threshold: float = 1e-6,
) -> tuple[list[str], pd.DataFrame]:
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(feature_matrix)
    keep = [c for c, ok in zip(feature_columns, selector.get_support()) if ok]
    report = pd.DataFrame({
        "feature": feature_columns,
        "variance": selector.variances_.round(6),
        "keep": selector.get_support(),
    }).sort_values("variance", ascending=False)
    return keep, report.reset_index(drop=True)


def mutual_info_selection(
    feature_matrix: np.ndarray,
    feature_columns: list[str],
    y: np.ndarray,
    top_k: int = 20,
) -> tuple[list[str], pd.DataFrame]:
    scores = mutual_info_classif(feature_matrix, y, random_state=42)
    table = pd.DataFrame({"feature": feature_columns, "mutual_info": scores.round(4)})
    table = table.sort_values("mutual_info", ascending=False).reset_index(drop=True)
    keep = table.head(top_k)["feature"].tolist()
    return keep, table


def boruta_selection(
    feature_matrix: np.ndarray,
    feature_columns: list[str],
    y: np.ndarray,
    max_iter: int = 50,
) -> tuple[list[str], pd.DataFrame]:
    """All-relevant feature selection via Boruta (requires ``pip install boruta``)."""
    boruta = require("boruta")
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    selector = boruta.BorutaPy(rf, n_estimators="auto", max_iter=max_iter, random_state=42)
    selector.fit(feature_matrix, y)
    keep = [c for c, ok in zip(feature_columns, selector.support_) if ok]
    table = pd.DataFrame({
        "feature": feature_columns,
        "rank": selector.ranking_,
        "confirmed": selector.support_,
        "tentative": selector.support_weak_,
    }).sort_values("rank")
    return keep, table.reset_index(drop=True)


def auto_select(
    feature_matrix: np.ndarray,
    feature_columns: list[str],
    y: np.ndarray | None = None,
    top_k: int = 20,
) -> tuple[list[str], pd.DataFrame]:
    """Best-effort selection.

    - If ``y`` is None or BorutaPy missing → variance + mutual-info
    - Else → BorutaPy when available, mutual-info otherwise.
    """
    keep, var_report = variance_threshold_selection(feature_matrix, feature_columns)
    if not keep:
        return feature_columns, var_report
    if y is None:
        return keep[:top_k], var_report

    if has("boruta"):
        try:
            return boruta_selection(feature_matrix, feature_columns, y)
        except Exception as exc:
            log.warning("Boruta failed, falling back to mutual_info: %s", exc)

    return mutual_info_selection(feature_matrix, feature_columns, y, top_k=top_k)
