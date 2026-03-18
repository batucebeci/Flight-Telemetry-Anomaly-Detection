"""Classify fault type: drift / stuck / bias / spike / dropout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


FaultType = Literal["drift", "stuck", "bias", "spike", "dropout", "unknown"]


@dataclass
class FaultDiagnosis:
    sensor: str
    fault_type: FaultType
    severity: float
    start_index: int
    end_index: int


def _rolling(values: np.ndarray, window: int, fn) -> np.ndarray:
    n = len(values)
    if n < window:
        return np.zeros(n)
    out = np.zeros(n)
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    for i in range(n):
        out[i] = fn(padded[i : i + window])
    return out


def classify_sensor(
    values: np.ndarray,
    threshold_z: float = 3.0,
    window: int = 30,
) -> tuple[FaultType, float]:
    """Inspect one sensor's series and pick the dominant fault type.

    Returns (fault_type, severity ∈ [0, 1]).
    """
    values = np.asarray(values, dtype=float)
    if values.size < window:
        return "unknown", 0.0

    diffs = np.diff(values, prepend=values[0])
    mean = float(np.mean(values))
    std = float(np.std(values))
    std = max(std, 1e-6)
    z = (values - mean) / std

    rolling_std = _rolling(values, window, np.std)
    stuck_score = float((rolling_std < 1e-3).mean())
    if stuck_score > 0.4:
        return "stuck", min(1.0, stuck_score)

    dropout_score = float(np.mean(np.isnan(values) | (values == 0) | np.isclose(values, np.nan)))
    if dropout_score > 0.15:
        return "dropout", min(1.0, dropout_score)

    # Trend detection — fit-residual ratio: if a line explains most of the
    # variance, the series is drifting rather than oscillating.
    x = np.arange(values.size)
    slope, intercept = np.polyfit(x, values, deg=1)
    fitted = slope * x + intercept
    total_var = float(np.var(values))
    residual_var = float(np.var(values - fitted))
    if total_var > 1e-6:
        r2 = max(0.0, 1.0 - residual_var / total_var)
        if r2 > 0.85 and abs(slope * values.size) > std * 0.5:
            return "drift", min(1.0, r2)

    # Bias = persistent offset from rolling mean
    rolling_mean = _rolling(values, window, np.mean)
    bias = float(np.mean(np.abs(values - rolling_mean) > 2 * std))
    if bias > 0.25:
        return "bias", min(1.0, bias * 2)

    # Spike = isolated large |z|
    spike = float((np.abs(z) > threshold_z).mean())
    if spike > 0.0:
        return "spike", min(1.0, spike * 5)

    return "unknown", 0.0


def classify_anomalies(
    df: pd.DataFrame,
    sensor_columns: list[str],
) -> pd.DataFrame:
    """Per-flight, per-sensor fault classification table."""
    rows = []
    if "flight_id" not in df.columns:
        return pd.DataFrame(columns=["flight_id", "sensor", "fault_type", "severity"])

    for flight_id, group in df.groupby("flight_id", sort=False):
        for sensor in sensor_columns:
            if sensor not in group.columns:
                continue
            ftype, sev = classify_sensor(group[sensor].to_numpy())
            if ftype == "unknown" and sev == 0.0:
                continue
            rows.append({
                "flight_id": flight_id, "sensor": sensor,
                "fault_type": ftype, "severity": round(sev, 3),
            })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values("severity", ascending=False).reset_index(drop=True)


def fault_distribution(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame(columns=["fault_type", "count"])
    return table["fault_type"].value_counts().reset_index(names=["fault_type", "count"])
