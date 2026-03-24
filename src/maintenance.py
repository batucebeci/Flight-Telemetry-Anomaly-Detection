"""Rule-based maintenance recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class MaintenanceRule:
    name: str
    component: str
    severity: str
    description: str
    recommendation: str
    condition: Callable[[pd.DataFrame], pd.Series]


def _motor_overheat(df: pd.DataFrame) -> pd.Series:
    if "motor_temperature" not in df.columns:
        return pd.Series(False, index=df.index)
    rolling = df["motor_temperature"].rolling(30, min_periods=10).mean()
    return rolling > 80.0


def _battery_decay(df: pd.DataFrame) -> pd.Series:
    if "battery_level" not in df.columns:
        return pd.Series(False, index=df.index)
    diff = df.groupby("flight_id")["battery_level"].diff().fillna(0)
    return diff < -3.0


def _gps_drift(df: pd.DataFrame) -> pd.Series:
    if "gps_satellite_count" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["gps_satellite_count"] < 5


def _vibration(df: pd.DataFrame) -> pd.Series:
    if "acceleration_magnitude" not in df.columns:
        if not {"acceleration_x", "acceleration_y", "acceleration_z"}.issubset(df.columns):
            return pd.Series(False, index=df.index)
        mag = np.sqrt(df["acceleration_x"]**2 + df["acceleration_y"]**2 + df["acceleration_z"]**2)
        return (mag - 9.81).abs() > 3.0
    return (df["acceleration_magnitude"] - 9.81).abs() > 3.0


def _signal_loss(df: pd.DataFrame) -> pd.Series:
    if "signal_strength" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["signal_strength"] < 30.0


DEFAULT_RULES: tuple[MaintenanceRule, ...] = (
    MaintenanceRule(
        name="Motor overheat pattern",
        component="motor / cooling fan",
        severity="critical",
        description="Motor temperature exceeded 80°C across a 30-sample window.",
        recommendation="Inspect motor windings and cooling fan bearings. "
                       "Replace thermal paste if temperature is sustained.",
        condition=_motor_overheat,
    ),
    MaintenanceRule(
        name="Rapid battery discharge",
        component="battery / power management",
        severity="warning",
        description="Battery level dropped more than 3% per second.",
        recommendation="Run a full charge/discharge calibration cycle and "
                       "check cell impedance; consider battery replacement.",
        condition=_battery_decay,
    ),
    MaintenanceRule(
        name="GPS signal degradation",
        component="GPS antenna",
        severity="warning",
        description="GPS satellite count fell below 5.",
        recommendation="Inspect GPS antenna for physical damage; verify shielding "
                       "from nearby electronics; reseat antenna connector.",
        condition=_gps_drift,
    ),
    MaintenanceRule(
        name="Excess vibration",
        component="propellers / motor mounts",
        severity="warning",
        description="Acceleration magnitude deviated from 1g by more than 3 m/s².",
        recommendation="Inspect propellers for cracks or imbalance; rebalance or "
                       "replace. Check motor mount tightness.",
        condition=_vibration,
    ),
    MaintenanceRule(
        name="Radio signal loss",
        component="radio / antenna",
        severity="info",
        description="Signal strength below 30%.",
        recommendation="Test radio link at full range; verify antenna orientation "
                       "and check for interference sources.",
        condition=_signal_loss,
    ),
)


def recommend(df: pd.DataFrame, rules: tuple[MaintenanceRule, ...] = DEFAULT_RULES) -> pd.DataFrame:
    """Return a table of maintenance recommendations grouped by flight."""
    rows = []
    if "flight_id" not in df.columns:
        return pd.DataFrame()
    for rule in rules:
        try:
            mask = rule.condition(df)
        except Exception:
            continue
        if not mask.any():
            continue
        for flight_id, count in df.loc[mask].groupby("flight_id").size().items():
            rows.append({
                "flight_id": flight_id,
                "rule": rule.name,
                "component": rule.component,
                "severity": rule.severity,
                "samples_triggered": int(count),
                "description": rule.description,
                "recommendation": rule.recommendation,
            })
    if not rows:
        return pd.DataFrame(columns=["flight_id", "rule", "component", "severity",
                                     "samples_triggered", "description", "recommendation"])
    severity_order = {"critical": 0, "warning": 1, "info": 2}
    out = pd.DataFrame(rows)
    out["__o"] = out["severity"].map(severity_order).fillna(99)
    return out.sort_values(["__o", "samples_triggered"], ascending=[True, False]) \
              .drop(columns="__o").reset_index(drop=True)
