"""Shared helpers."""

from __future__ import annotations

import pandas as pd

from .config import CONFIG, ensure_runtime_dirs


PROJECT_ROOT = CONFIG.paths.project_root
DATA_DIR = CONFIG.paths.data_dir
OUTPUTS_DIR = CONFIG.paths.outputs_dir
MODELS_DIR = CONFIG.paths.models_dir

REQUIRED_COLUMNS: tuple[str, ...] = ("timestamp", "flight_id")

DEFAULT_SENSOR_COLUMNS: tuple[str, ...] = (
    "altitude",
    "speed",
    "battery_level",
    "motor_temperature",
    "acceleration_x",
    "acceleration_y",
    "acceleration_z",
    "heading",
    "signal_strength",
    "vertical_speed",
    "distance_to_home",
    "gps_satellite_count",
    "wind_speed",
)


_DERIVED_COLUMNS: frozenset[str] = frozenset({
    "is_anomaly", "anomaly_score", "risk_level", "model_name",
    "anomaly_label", "anomaly_type",
    "hour", "minute", "second", "elapsed_time",
})


def ensure_output_dirs() -> None:
    """Compatibility wrapper around the new config-driven helper."""
    ensure_runtime_dirs()


def numeric_sensor_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric columns that represent raw sensor readings.

    Excludes identifiers, labels, and detector-augmented columns.
    """
    excluded = _DERIVED_COLUMNS | {"flight_id", "timestamp"}
    return [
        col for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]


def format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def format_score(value: float, decimals: int = 4) -> str:
    return f"{value:.{decimals}f}"
