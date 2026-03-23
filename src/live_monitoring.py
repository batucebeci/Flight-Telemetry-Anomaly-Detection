"""Streaming anomaly detection over a sliding window."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .config import CONFIG
from .logger import get_logger


log = get_logger(__name__)


@dataclass
class StreamState:
    """Mutable container that grows as new chunks are processed.

    Internally accumulates scored chunks in a list; ``processed`` is materialized
    on demand so the streaming hot-loop stays O(chunk_size) rather than O(n²)
    that a per-step ``pd.concat`` would produce.
    """
    detector: IsolationForest
    feature_columns: list[str]
    mean: np.ndarray
    std: np.ndarray
    _chunks: list[pd.DataFrame] = field(default_factory=list)
    _cached_processed: pd.DataFrame | None = field(default=None, repr=False)
    total_anomalies: int = 0

    def standardize(self, matrix: np.ndarray) -> np.ndarray:
        std = np.where(self.std < 1e-12, 1.0, self.std)
        return (matrix - self.mean) / std

    @property
    def processed(self) -> pd.DataFrame:
        if self._cached_processed is not None and len(self._cached_processed) == sum(len(c) for c in self._chunks):
            return self._cached_processed
        if not self._chunks:
            self._cached_processed = pd.DataFrame()
        else:
            self._cached_processed = pd.concat(self._chunks, ignore_index=True, copy=False)
        return self._cached_processed


def fit_baseline(
    df: pd.DataFrame,
    feature_columns: list[str],
    warmup_ratio: float = 0.3,
    contamination: float | None = None,
) -> StreamState:
    """Train the baseline detector on the first ``warmup_ratio`` of rows.

    The warmup matrix's mean/std are reused to normalize later chunks, so we
    avoid leaking the future into the standardization step.
    """
    if not feature_columns:
        raise ValueError("feature_columns must be non-empty")
    contamination = contamination or CONFIG.models.contamination
    warmup = max(50, int(len(df) * warmup_ratio))
    warmup = min(warmup, len(df))

    warmup_matrix = df[feature_columns].iloc[:warmup].to_numpy(dtype=float)
    warmup_matrix = np.nan_to_num(warmup_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    mean = warmup_matrix.mean(axis=0)
    std = warmup_matrix.std(axis=0)
    std_safe = np.where(std < 1e-12, 1.0, std)
    scaled = (warmup_matrix - mean) / std_safe

    detector = IsolationForest(
        n_estimators=CONFIG.models.iforest_estimators,
        contamination=contamination,
        random_state=CONFIG.models.random_state,
        n_jobs=-1,
    )
    detector.fit(scaled)
    log.info("Streaming baseline fit on %d warmup rows", warmup)

    return StreamState(
        detector=detector,
        feature_columns=list(feature_columns),
        mean=mean,
        std=std_safe,
    )


def score_chunk(state: StreamState, chunk: pd.DataFrame) -> pd.DataFrame:
    """Score a single chunk and append it to ``state.processed``."""
    if chunk.empty:
        return chunk

    matrix = chunk[state.feature_columns].to_numpy(dtype=float)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    scaled = state.standardize(matrix)

    # decision_function gives us both signal and decision in one tree traversal
    # — calling score_samples + predict would double the work.
    decision = state.detector.decision_function(scaled)
    preds = np.where(decision < 0, -1, 1)

    inverted = -decision
    if inverted.size and inverted.max() - inverted.min() > 1e-12:
        norm = (inverted - inverted.min()) / (inverted.max() - inverted.min())
    else:
        norm = np.zeros_like(inverted)

    out = chunk.copy()
    out["anomaly_score"] = norm
    out["is_anomaly"] = (preds == -1).astype(int)
    out["risk_level"] = np.where(
        norm >= CONFIG.risk.high_threshold, "High",
        np.where(norm >= CONFIG.risk.medium_threshold, "Medium", "Low"),
    )

    state._chunks.append(out)
    state._cached_processed = None
    state.total_anomalies += int(out["is_anomaly"].sum())
    return out


def iter_chunks(df: pd.DataFrame, chunk_size: int) -> Iterator[pd.DataFrame]:
    """Yield consecutive ``chunk_size`` slices of ``df``."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    for start in range(0, len(df), chunk_size):
        yield df.iloc[start : start + chunk_size]
