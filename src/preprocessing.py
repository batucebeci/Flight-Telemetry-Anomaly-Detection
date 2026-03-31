"""Cleaning and feature engineering for telemetry data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import CONFIG
from .logger import get_logger
from .utils import numeric_sensor_columns


log = get_logger(__name__)

EARTH_RADIUS_M = 6_371_000.0


@dataclass
class PreparedData:
    """Holds the model-ready feature matrix alongside the augmented frame."""
    df: pd.DataFrame
    feature_columns: list[str]
    feature_matrix: np.ndarray
    scaler: StandardScaler


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Forward then back fill numeric gaps within each flight."""
    df = df.copy()
    numeric_cols = numeric_sensor_columns(df)
    if "flight_id" in df.columns:
        df[numeric_cols] = (
            df.groupby("flight_id")[numeric_cols]
            .transform(lambda g: g.ffill().bfill())
        )
    else:
        df[numeric_cols] = df[numeric_cols].ffill().bfill()
    df[numeric_cols] = df[numeric_cols].fillna(0)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["minute"] = ts.dt.minute
    df["second"] = ts.dt.second
    if "flight_id" in df.columns:
        df["elapsed_time"] = (
            df.groupby("flight_id")["timestamp"]
            .transform(lambda g: (g - g.min()).dt.total_seconds())
        )
    else:
        df["elapsed_time"] = (ts - ts.min()).dt.total_seconds()
    return df


def _group_diff(df: pd.DataFrame, col: str) -> pd.Series:
    if "flight_id" in df.columns:
        return df.groupby("flight_id")[col].diff().fillna(0)
    return df[col].diff().fillna(0)


def _group_rolling(df: pd.DataFrame, col: str, window: int, fn: str) -> pd.Series:
    series = df.groupby("flight_id")[col] if "flight_id" in df.columns else df[col]
    rolled = series.transform(
        lambda g: getattr(g.rolling(window=window, min_periods=1), fn)()
    ) if "flight_id" in df.columns else getattr(
        df[col].rolling(window=window, min_periods=1), fn
    )()
    return rolled.fillna(0)


def add_change_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-flight first-derivative features highlighting rapid changes."""
    df = df.copy()
    diff_targets = {
        "speed": "speed_change",
        "altitude": "altitude_change",
        "motor_temperature": "temperature_change_rate",
        "signal_strength": "signal_change",
    }
    for source, derived in diff_targets.items():
        if source in df.columns:
            df[derived] = _group_diff(df, source)

    if "battery_level" in df.columns:
        df["battery_drop_rate"] = -_group_diff(df, "battery_level")

    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Multi-window rolling mean/std for the most informative sensors."""
    df = df.copy()
    targets = ("motor_temperature", "acceleration_z", "speed", "altitude")
    for col in targets:
        if col not in df.columns:
            continue
        for window in CONFIG.features.rolling_windows:
            df[f"rolling_mean_{col}_{window}"] = _group_rolling(df, col, window, "mean")
            df[f"rolling_std_{col}_{window}"] = _group_rolling(df, col, window, "std")
    return df


def _haversine_speed(lat: np.ndarray, lon: np.ndarray, dt_s: np.ndarray) -> np.ndarray:
    """Great-circle ground speed (m/s) between consecutive points."""
    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    dlat = np.diff(lat_rad, prepend=lat_rad[0])
    dlon = np.diff(lon_rad, prepend=lon_rad[0])
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_rad) * np.cos(np.roll(lat_rad, 1)) * np.sin(dlon / 2) ** 2
    dist = 2 * EARTH_RADIUS_M * np.arcsin(np.clip(np.sqrt(a), 0, 1))
    dt_safe = np.where(dt_s <= 0, 1.0, dt_s)
    speed = dist / dt_safe
    speed[0] = 0.0
    return speed


def add_geospatial_features(df: pd.DataFrame) -> pd.DataFrame:
    """GPS-derived ground speed and reported-vs-derived speed delta."""
    if not CONFIG.features.include_haversine:
        return df
    if "latitude" not in df.columns or "longitude" not in df.columns:
        return df

    df = df.copy()
    if "flight_id" in df.columns:
        speeds = []
        for _, group in df.groupby("flight_id", sort=False):
            ts = group["timestamp"].astype("int64").to_numpy() / 1e9
            dt = np.diff(ts, prepend=ts[0])
            speeds.append(
                _haversine_speed(
                    group["latitude"].to_numpy(),
                    group["longitude"].to_numpy(),
                    dt,
                )
            )
        df["gps_ground_speed"] = np.concatenate(speeds)
    else:
        ts = df["timestamp"].astype("int64").to_numpy() / 1e9
        dt = np.diff(ts, prepend=ts[0])
        df["gps_ground_speed"] = _haversine_speed(
            df["latitude"].to_numpy(), df["longitude"].to_numpy(), dt
        )

    if "speed" in df.columns:
        df["speed_mismatch"] = (df["speed"] - df["gps_ground_speed"]).abs()
    return df


def add_acceleration_magnitude(df: pd.DataFrame) -> pd.DataFrame:
    """L2 norm of the three-axis accelerometer minus gravity baseline."""
    axes = ("acceleration_x", "acceleration_y", "acceleration_z")
    if not all(a in df.columns for a in axes):
        return df
    df = df.copy()
    magnitude = np.sqrt(
        df["acceleration_x"] ** 2
        + df["acceleration_y"] ** 2
        + df["acceleration_z"] ** 2
    )
    df["acceleration_magnitude"] = magnitude
    df["acceleration_excess"] = (magnitude - 9.81).abs()
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise multiplicative terms that often correlate with mechanical stress."""
    if not CONFIG.features.include_interactions:
        return df
    df = df.copy()
    if {"battery_level", "motor_temperature"}.issubset(df.columns):
        df["battery_temp_interaction"] = (
            (100 - df["battery_level"]) * (df["motor_temperature"] - 30).clip(lower=0)
        )
    if {"altitude", "speed"}.issubset(df.columns):
        df["altitude_speed_interaction"] = df["altitude"] * df["speed"]
    if {"wind_speed", "speed"}.issubset(df.columns):
        df["headwind_proxy"] = (df["speed"] - df["wind_speed"]).abs()
    return df


def _spectral_energy(series: np.ndarray, window: int, top_k: int) -> np.ndarray:
    """Rolling FFT — top-k frequency-bin energy for each row.

    Fully vectorized with sliding_window_view + a single batch FFT, so the
    Python loop overhead per sample is gone.
    """
    n = len(series)
    if n < window or window < 4:
        return np.zeros(n)

    pad = window // 2
    padded = np.pad(series, pad, mode="edge")
    # sliding_window_view returns shape (n, window) without copying.
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)[:n]
    centered = windows - windows.mean(axis=1, keepdims=True)
    spec = np.abs(np.fft.rfft(centered, axis=1))
    k = min(top_k, spec.shape[1])
    # np.partition is O(n*log(k)) ≪ full sort
    topk_unsorted = np.partition(spec, -k, axis=1)[:, -k:]
    return topk_unsorted.sum(axis=1).astype(float)


def add_fft_features(df: pd.DataFrame) -> pd.DataFrame:
    """Spectral energy on vibration-related channels."""
    if not CONFIG.features.include_fft:
        return df
    targets = ("acceleration_z", "motor_temperature")
    available = [c for c in targets if c in df.columns]
    if not available:
        return df

    df = df.copy()
    window = CONFIG.features.fft_window
    top_k = CONFIG.features.fft_top_k

    if "flight_id" in df.columns:
        for col in available:
            energies = []
            for _, group in df.groupby("flight_id", sort=False):
                energies.append(_spectral_energy(group[col].to_numpy(), window, top_k))
            df[f"fft_energy_{col}"] = np.concatenate(energies)
    else:
        for col in available:
            df[f"fft_energy_{col}"] = _spectral_energy(df[col].to_numpy(), window, top_k)
    return df


_NON_FEATURE_COLUMNS = {"hour", "minute", "second", "elapsed_time"}


def select_feature_columns(df: pd.DataFrame, exclude: tuple[str, ...] = ()) -> list[str]:
    """Choose numeric model inputs, dropping identifiers, labels, and time stamps."""
    cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and c not in {"flight_id", "timestamp", "anomaly_label", "is_anomaly",
                      "anomaly_score", "risk_level"}
        and c not in _NON_FEATURE_COLUMNS
        and c not in exclude
    ]
    return cols


def prepare(df: pd.DataFrame, scale: bool = True, fast: bool = False) -> PreparedData:
    """Full preprocessing pipeline → returns features ready for modeling.

    When ``fast=True``, the expensive FFT + interaction features are skipped
    so iterative UI experiments stay snappy.
    """
    import time
    started = time.perf_counter()
    log.info("Preparing features on %d rows (fast=%s)", len(df), fast)
    cleaned = fill_missing(df)
    cleaned = add_time_features(cleaned)
    cleaned = add_change_features(cleaned)
    cleaned = add_rolling_features(cleaned)
    cleaned = add_geospatial_features(cleaned)
    cleaned = add_acceleration_magnitude(cleaned)
    if not fast:
        cleaned = add_interaction_features(cleaned)
        cleaned = add_fft_features(cleaned)

    feature_columns = select_feature_columns(cleaned)
    log.info("Selected %d features", len(feature_columns))

    matrix = cleaned[feature_columns].to_numpy(dtype=float)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    if scale:
        matrix = scaler.fit_transform(matrix)
    else:
        scaler.fit(matrix)

    log.info("Feature pipeline done in %.2fs", time.perf_counter() - started)
    return PreparedData(
        df=cleaned,
        feature_columns=feature_columns,
        feature_matrix=matrix,
        scaler=scaler,
    )
