"""Online / incremental anomaly detection (river + Welford fallback)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .logger import get_logger
from .optional_deps import has, require


log = get_logger(__name__)


@dataclass
class AnomalyScore:
    score: float
    is_anomaly: int
    extra: dict = field(default_factory=dict)


@dataclass
class IncrementalMeanShiftDetector:
    """Welford running mean/std → mahalanobis-like distance per feature.

    Lightweight, dependency-free. Treats the input as a flat numeric vector.
    """
    n: int = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None
    threshold: float = 3.0  # z-score magnitude triggering anomaly

    def _ensure(self, dim: int) -> None:
        if self.mean is None:
            self.mean = np.zeros(dim)
            self.m2 = np.zeros(dim)

    def update(self, vector: np.ndarray) -> AnomalyScore:
        vector = np.asarray(vector, dtype=float)
        self._ensure(vector.size)
        self.n += 1
        delta = vector - self.mean
        self.mean += delta / self.n
        delta2 = vector - self.mean
        self.m2 += delta * delta2
        var = self.m2 / max(1, self.n - 1)
        std = np.where(var < 1e-12, 1.0, np.sqrt(var))
        z = (vector - self.mean) / std
        worst = float(np.max(np.abs(z)))
        return AnomalyScore(
            score=min(1.0, worst / (self.threshold * 2)),
            is_anomaly=int(worst > self.threshold),
            extra={"max_abs_z": worst},
        )


@dataclass
class RiverHalfSpaceTrees:
    """River-backed streaming detector. Requires `pip install river`."""
    n_trees: int = 25
    height: int = 8
    window_size: int = 250
    _model: Any | None = None

    def _ensure_model(self):
        if self._model is None:
            river_anomaly = require("river").anomaly
            self._model = river_anomaly.HalfSpaceTrees(
                n_trees=self.n_trees,
                height=self.height,
                window_size=self.window_size,
                seed=42,
            )

    def update(self, vector_dict: dict[str, float]) -> AnomalyScore:
        self._ensure_model()
        score = self._model.score_one(vector_dict)
        self._model = self._model.learn_one(vector_dict)
        is_anomaly = int(score > 0.7)
        return AnomalyScore(score=float(score), is_anomaly=is_anomaly)


def make_detector(kind: str = "auto") -> Any:
    if kind == "river" or (kind == "auto" and has("river")):
        log.info("Using river HalfSpaceTrees")
        return RiverHalfSpaceTrees()
    log.info("Using IncrementalMeanShiftDetector")
    return IncrementalMeanShiftDetector()


def stream_dataframe(
    df: pd.DataFrame,
    feature_columns: list[str],
    detector: Any | None = None,
) -> pd.DataFrame:
    """Run a detector over a DataFrame row-by-row and return scored frame."""
    detector = detector or make_detector()
    using_river = isinstance(detector, RiverHalfSpaceTrees)
    scores: list[float] = []
    flags: list[int] = []
    for _, row in df.iterrows():
        if using_river:
            payload = {c: float(row[c]) for c in feature_columns if not math.isnan(row[c])}
            result = detector.update(payload)
        else:
            payload = row[feature_columns].to_numpy(dtype=float)
            result = detector.update(payload)
        scores.append(result.score)
        flags.append(result.is_anomaly)
    out = df.copy()
    out["anomaly_score"] = scores
    out["is_anomaly"] = flags
    return out
