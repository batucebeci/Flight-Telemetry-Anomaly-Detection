"""CSV / Parquet loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from typing import IO, Union

import pandas as pd

from .schema import validate_dataframe
from .utils import REQUIRED_COLUMNS, numeric_sensor_columns


CsvSource = Union[str, IO[bytes], IO[str], BytesIO, StringIO]


@dataclass
class DatasetSummary:
    n_rows: int
    n_cols: int
    n_flights: int
    start_time: pd.Timestamp | None
    end_time: pd.Timestamp | None
    missing_ratio: float
    sensor_columns: list[str]
    has_anomaly_label: bool


class DataValidationError(ValueError):
    pass


def _normalize(df: pd.DataFrame, validate: bool) -> pd.DataFrame:
    if df.empty:
        raise DataValidationError("Dataset is empty.")
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataValidationError(
            f"Missing required columns: {missing}. Required: {list(REQUIRED_COLUMNS)}"
        )
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].isna().all():
        raise DataValidationError("Could not parse `timestamp` column to datetime.")
    if validate:
        report = validate_dataframe(df)
        if report.errors:
            raise DataValidationError("; ".join(report.errors))
    return df.sort_values(["flight_id", "timestamp"]).reset_index(drop=True)


def load_csv(source: CsvSource, validate: bool = True) -> pd.DataFrame:
    """Read a CSV from path or file-like object and normalize core columns."""
    return _normalize(pd.read_csv(source), validate=validate)


def load_parquet(path: str | Path, validate: bool = True) -> pd.DataFrame:
    """Read a Parquet file. Much faster than CSV for large datasets."""
    return _normalize(pd.read_parquet(path), validate=validate)


def load_any(path: str | Path, validate: bool = True) -> pd.DataFrame:
    """Dispatch by extension: ``.parquet`` → parquet, otherwise CSV."""
    p = Path(path)
    if p.suffix.lower() in {".parquet", ".pq"}:
        return load_parquet(p, validate=validate)
    return load_csv(p, validate=validate)


def to_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to Parquet, returning the resolved path."""
    path = Path(path)
    df.to_parquet(path, index=False)
    return path


def summarize(df: pd.DataFrame) -> DatasetSummary:
    sensor_cols = numeric_sensor_columns(df)
    missing_ratio = float(df[sensor_cols].isna().mean().mean()) if sensor_cols else 0.0
    return DatasetSummary(
        n_rows=int(len(df)),
        n_cols=int(df.shape[1]),
        n_flights=int(df["flight_id"].nunique()) if "flight_id" in df.columns else 0,
        start_time=df["timestamp"].min() if "timestamp" in df.columns else None,
        end_time=df["timestamp"].max() if "timestamp" in df.columns else None,
        missing_ratio=missing_ratio,
        sensor_columns=sensor_cols,
        has_anomaly_label="anomaly_label" in df.columns,
    )
