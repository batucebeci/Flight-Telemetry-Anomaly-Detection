"""Concept drift detection: KS test, PSI, and Page-Hinkley."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .logger import get_logger


log = get_logger(__name__)


def ks_test_per_feature(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    columns = columns or [c for c in reference.columns
                          if c in current.columns and pd.api.types.is_numeric_dtype(reference[c])]
    rows = []
    for col in columns:
        ref = reference[col].dropna().to_numpy()
        cur = current[col].dropna().to_numpy()
        if len(ref) < 2 or len(cur) < 2:
            continue
        try:
            stat, p = stats.ks_2samp(ref, cur)
        except Exception as exc:
            log.warning("KS test failed for %s: %s", col, exc)
            continue
        rows.append({
            "feature": col,
            "ks_statistic": float(stat),
            "p_value": float(p),
            "drift_detected": bool(p < alpha),
        })
    return pd.DataFrame(rows).sort_values("ks_statistic", ascending=False).reset_index(drop=True)


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
) -> float:
    """PSI computed on a shared binning of reference & current data."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size < 2 or current.size < 2:
        return 0.0
    cuts = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(cuts) < 2:
        return 0.0
    ref_hist, _ = np.histogram(reference, bins=cuts)
    cur_hist, _ = np.histogram(current, bins=cuts)
    ref_pct = np.where(ref_hist == 0, 1e-6, ref_hist / ref_hist.sum())
    cur_pct = np.where(cur_hist == 0, 1e-6, cur_hist / cur_hist.sum())
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_per_feature(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    columns = columns or [c for c in reference.columns
                          if c in current.columns and pd.api.types.is_numeric_dtype(reference[c])]
    rows = []
    for col in columns:
        psi = population_stability_index(reference[col].to_numpy(), current[col].to_numpy())
        if psi < 0.1:
            band = "stable"
        elif psi < 0.25:
            band = "slight drift"
        else:
            band = "significant drift"
        rows.append({"feature": col, "psi": round(psi, 4), "band": band})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def compare_windows(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Combined KS + PSI report joined on feature name."""
    ks = ks_test_per_feature(reference, current, columns)
    psi = psi_per_feature(reference, current, columns)
    if ks.empty and psi.empty:
        return pd.DataFrame()
    return ks.merge(psi, on="feature", how="outer").fillna({"psi": 0.0, "band": "unknown"})


@dataclass
class PageHinkleyDetector:
    """Streaming concept drift detector.

    Tracks the cumulative deviation of incoming values from their running
    mean. When the gap between min cumulative sum and current sum exceeds
    ``threshold``, ``drift_detected`` flips True.
    """
    delta: float = 0.005
    threshold: float = 50.0
    alpha: float = 0.9999

    _mean: float = field(default=0.0, init=False)
    _n: int = field(default=0, init=False)
    _cumsum: float = field(default=0.0, init=False)
    _min_cumsum: float = field(default=0.0, init=False)
    drift_detected: bool = field(default=False, init=False)

    def update(self, value: float) -> bool:
        self._n += 1
        self._mean = self.alpha * self._mean + (1 - self.alpha) * value if self._n > 1 else value
        self._cumsum += (value - self._mean - self.delta)
        self._min_cumsum = min(self._min_cumsum, self._cumsum)
        if self._cumsum - self._min_cumsum > self.threshold:
            self.drift_detected = True
        return self.drift_detected

    def reset(self) -> None:
        self._mean = 0.0
        self._n = 0
        self._cumsum = 0.0
        self._min_cumsum = 0.0
        self.drift_detected = False


def page_hinkley_run(values: np.ndarray, **kwargs) -> pd.DataFrame:
    """Batch helper — return per-step state for visualization."""
    det = PageHinkleyDetector(**kwargs)
    rows = []
    for i, v in enumerate(values):
        det.update(float(v))
        rows.append({"step": i, "value": float(v),
                     "cumsum": det._cumsum, "drift": det.drift_detected})
    return pd.DataFrame(rows)
