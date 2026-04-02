"""Pydantic schemas for telemetry data validation."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

import pandas as pd

from .logger import get_logger
from .optional_deps import has, require


log = get_logger(__name__)


class _StubBaseModel:
    """Tiny fallback so importing this module doesn't crash without pydantic."""
    def __init__(self, **data):
        for k, v in data.items():
            setattr(self, k, v)


if has("pydantic"):
    pydantic = require("pydantic")
    BaseModel = pydantic.BaseModel
    Field = pydantic.Field
    validator = pydantic.field_validator if hasattr(pydantic, "field_validator") else pydantic.validator
else:
    BaseModel = _StubBaseModel
    def Field(default=None, **_kwargs):
        return default
    def validator(*_args, **_kwargs):
        def _wrap(fn):
            return fn
        return _wrap


class TelemetryRow(BaseModel):
    timestamp: datetime
    flight_id: str
    altitude: Optional[float] = None
    speed: Optional[float] = None
    battery_level: Optional[float] = None
    motor_temperature: Optional[float] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    signal_strength: Optional[float] = None
    gps_satellite_count: Optional[float] = None
    wind_speed: Optional[float] = None
    anomaly_label: Optional[int] = None

    class Config:
        extra = "allow"


class TelemetryReport(BaseModel):
    total_rows: int
    invalid_rows: List[int] = []
    errors: List[str] = []
    warnings: List[str] = []

    @property
    def is_valid(self) -> bool:
        return not self.errors


def validate_dataframe(df: pd.DataFrame) -> TelemetryReport:
    """Validate a DataFrame and return a structured report.

    Failure conditions:
    - missing required columns
    - timestamps that cannot be parsed
    - battery_level outside [0, 110]
    - latitude/longitude outside valid ranges
    - signal_strength outside [0, 100]
    """
    errors: list[str] = []
    warnings: list[str] = []
    invalid_rows: list[int] = []

    if df.empty:
        errors.append("DataFrame is empty.")
        return TelemetryReport(total_rows=0, invalid_rows=[], errors=errors, warnings=warnings)

    for col in ("timestamp", "flight_id"):
        if col not in df.columns:
            errors.append(f"Missing required column: {col}")
    if errors:
        return TelemetryReport(total_rows=len(df), invalid_rows=[], errors=errors, warnings=warnings)

    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        try:
            pd.to_datetime(df["timestamp"], errors="raise")
        except (ValueError, TypeError) as exc:
            errors.append(f"Could not parse timestamp column: {exc}")

    ranges = {
        "battery_level": (0.0, 110.0),
        "latitude": (-90.0, 90.0),
        "longitude": (-180.0, 180.0),
        "signal_strength": (0.0, 100.0),
        "gps_satellite_count": (0.0, 50.0),
    }
    for col, (lo, hi) in ranges.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        mask = (series < lo) | (series > hi)
        bad_idx = df.index[mask.fillna(False)].tolist()
        if bad_idx:
            warnings.append(
                f"{col}: {len(bad_idx)} rows outside [{lo}, {hi}] — clipping recommended"
            )
            invalid_rows.extend(bad_idx)

    if "flight_id" in df.columns and df["flight_id"].isna().any():
        errors.append("flight_id has NaN values.")

    return TelemetryReport(
        total_rows=len(df),
        invalid_rows=sorted(set(invalid_rows)),
        errors=errors,
        warnings=warnings,
    )
