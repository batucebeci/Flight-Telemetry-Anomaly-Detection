"""Synthetic flight telemetry data generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np
import pandas as pd


SENSOR_COLUMNS: tuple[str, ...] = (
    "altitude",
    "speed",
    "battery_level",
    "motor_temperature",
    "latitude",
    "longitude",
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

ANOMALY_TYPES: tuple[str, ...] = (
    "motor_temperature_spike",
    "battery_drop",
    "gps_jump",
    "signal_loss",
    "altitude_drop",
    "acceleration_spike",
    "satellite_drop",
)


@dataclass
class FlightConfig:
    flight_id: str
    n_samples: int = 600
    start_time: datetime = field(default_factory=lambda: datetime(2026, 1, 1, 10, 0, 0))
    sample_interval_s: float = 1.0
    home_lat: float = 40.7654
    home_lon: float = 29.9401
    cruise_altitude: float = 120.0
    cruise_speed: float = 14.0
    noise_scale: float = 1.0


def _flight_phases(n_samples: int) -> tuple[slice, slice, slice]:
    """Split a flight into takeoff / cruise / landing index ranges."""
    takeoff_end = max(int(n_samples * 0.15), 1)
    landing_start = int(n_samples * 0.85)
    return (
        slice(0, takeoff_end),
        slice(takeoff_end, landing_start),
        slice(landing_start, n_samples),
    )


def _generate_normal_flight(cfg: FlightConfig, rng: np.random.Generator) -> pd.DataFrame:
    n = cfg.n_samples
    timestamps = [cfg.start_time + timedelta(seconds=i * cfg.sample_interval_s) for i in range(n)]

    takeoff, cruise, landing = _flight_phases(n)

    # Altitude profile: linear climb, stable cruise, linear descent.
    altitude = np.empty(n)
    altitude[takeoff] = np.linspace(0, cfg.cruise_altitude, takeoff.stop - takeoff.start)
    altitude[cruise] = cfg.cruise_altitude
    altitude[landing] = np.linspace(cfg.cruise_altitude, 0, landing.stop - landing.start)
    altitude += rng.normal(0, 1.5 * cfg.noise_scale, n)
    altitude = np.clip(altitude, 0, None)

    # Speed mirrors altitude phase but stays positive.
    speed = np.empty(n)
    speed[takeoff] = np.linspace(2, cfg.cruise_speed, takeoff.stop - takeoff.start)
    speed[cruise] = cfg.cruise_speed + rng.normal(0, 0.6 * cfg.noise_scale, cruise.stop - cruise.start)
    speed[landing] = np.linspace(cfg.cruise_speed, 1, landing.stop - landing.start)
    speed = np.clip(speed + rng.normal(0, 0.3 * cfg.noise_scale, n), 0, None)

    # Battery decays roughly linearly from 100% to ~20%.
    battery_level = np.linspace(100.0, 22.0, n) + rng.normal(0, 0.4 * cfg.noise_scale, n)
    battery_level = np.clip(battery_level, 0, 100)

    # Motor temperature warms up then plateaus, dips slightly during landing.
    motor_temperature = np.empty(n)
    motor_temperature[takeoff] = np.linspace(35, 55, takeoff.stop - takeoff.start)
    motor_temperature[cruise] = 55 + rng.normal(0, 1.2 * cfg.noise_scale, cruise.stop - cruise.start)
    motor_temperature[landing] = np.linspace(55, 48, landing.stop - landing.start)
    motor_temperature += rng.normal(0, 0.6 * cfg.noise_scale, n)

    # GPS as a random walk in meters converted to deg (~111 km per deg).
    step_m = np.clip(speed, 0, None) * cfg.sample_interval_s
    heading_rad = np.cumsum(rng.normal(0, 0.05, n)) + np.pi / 2
    d_lat = np.cos(heading_rad) * step_m / 111_000.0
    d_lon = np.sin(heading_rad) * step_m / (111_000.0 * np.cos(np.deg2rad(cfg.home_lat)))
    latitude = cfg.home_lat + np.cumsum(d_lat)
    longitude = cfg.home_lon + np.cumsum(d_lon)

    heading_deg = (np.rad2deg(heading_rad) % 360.0)

    # Acceleration around gravity on z-axis with light vibration.
    acceleration_x = rng.normal(0, 0.05 * cfg.noise_scale, n)
    acceleration_y = rng.normal(0, 0.05 * cfg.noise_scale, n)
    acceleration_z = 9.81 + rng.normal(0, 0.05 * cfg.noise_scale, n)

    # Signal stays high with occasional small dips.
    signal_strength = 92.0 + rng.normal(0, 1.2 * cfg.noise_scale, n)
    signal_strength = np.clip(signal_strength, 0, 100)

    # Vertical speed derived from altitude.
    vertical_speed = np.gradient(altitude, cfg.sample_interval_s)

    # Distance to home from haversine-lite (small distances → flat earth ok).
    dx = (longitude - cfg.home_lon) * 111_000.0 * np.cos(np.deg2rad(cfg.home_lat))
    dy = (latitude - cfg.home_lat) * 111_000.0
    distance_to_home = np.sqrt(dx**2 + dy**2)

    gps_satellite_count = np.clip(
        np.round(12 + rng.normal(0, 0.7, n)).astype(int), 4, 20
    )
    wind_speed = np.clip(4.0 + rng.normal(0, 0.8 * cfg.noise_scale, n), 0, None)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "flight_id": cfg.flight_id,
            "altitude": altitude,
            "speed": speed,
            "battery_level": battery_level,
            "motor_temperature": motor_temperature,
            "latitude": latitude,
            "longitude": longitude,
            "acceleration_x": acceleration_x,
            "acceleration_y": acceleration_y,
            "acceleration_z": acceleration_z,
            "heading": heading_deg,
            "signal_strength": signal_strength,
            "vertical_speed": vertical_speed,
            "distance_to_home": distance_to_home,
            "gps_satellite_count": gps_satellite_count,
            "wind_speed": wind_speed,
            "anomaly_label": 0,
            "anomaly_type": "",
        }
    )


def _inject_anomaly(
    df: pd.DataFrame,
    anomaly_type: str,
    rng: np.random.Generator,
) -> None:
    """Mutate `df` in place by adding one anomaly window of the requested type."""
    n = len(df)
    if n < 20:
        return

    window_len = int(rng.integers(5, max(6, n // 30)))
    start = int(rng.integers(0, n - window_len))
    end = start + window_len
    idx = slice(start, end)

    if anomaly_type == "motor_temperature_spike":
        bump = rng.uniform(35, 55, window_len)
        df.loc[df.index[idx], "motor_temperature"] += bump
    elif anomaly_type == "battery_drop":
        drop = np.linspace(0, rng.uniform(20, 35), window_len)
        df.loc[df.index[idx], "battery_level"] -= drop
        df["battery_level"] = df["battery_level"].clip(lower=0)
    elif anomaly_type == "gps_jump":
        jump_lat = rng.uniform(0.005, 0.02) * rng.choice([-1, 1])
        jump_lon = rng.uniform(0.005, 0.02) * rng.choice([-1, 1])
        df.loc[df.index[idx], "latitude"] += jump_lat
        df.loc[df.index[idx], "longitude"] += jump_lon
    elif anomaly_type == "signal_loss":
        df.loc[df.index[idx], "signal_strength"] = rng.uniform(10, 30, window_len)
    elif anomaly_type == "altitude_drop":
        drop = np.linspace(0, rng.uniform(40, 80), window_len)
        df.loc[df.index[idx], "altitude"] = (df.loc[df.index[idx], "altitude"] - drop).clip(lower=0)
    elif anomaly_type == "acceleration_spike":
        df.loc[df.index[idx], "acceleration_x"] += rng.normal(0, 3.0, window_len)
        df.loc[df.index[idx], "acceleration_y"] += rng.normal(0, 3.0, window_len)
        df.loc[df.index[idx], "acceleration_z"] += rng.normal(0, 4.0, window_len)
    elif anomaly_type == "satellite_drop":
        df.loc[df.index[idx], "gps_satellite_count"] = rng.integers(2, 5, window_len)
    else:
        return

    df.loc[df.index[idx], "anomaly_label"] = 1
    existing = df.loc[df.index[idx], "anomaly_type"]
    df.loc[df.index[idx], "anomaly_type"] = np.where(
        existing.eq(""), anomaly_type, existing + "|" + anomaly_type
    )


def generate_flight(
    cfg: FlightConfig,
    anomaly_ratio: float = 0.03,
    anomaly_types: Sequence[str] | None = None,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Generate a single flight with optional injected anomalies."""
    rng = rng if rng is not None else np.random.default_rng()
    df = _generate_normal_flight(cfg, rng)

    if anomaly_ratio <= 0:
        return df

    types = list(anomaly_types) if anomaly_types else list(ANOMALY_TYPES)
    target_anomaly_rows = int(cfg.n_samples * anomaly_ratio)
    injected = 0
    safety_counter = 0
    while injected < target_anomaly_rows and safety_counter < 40:
        anomaly_type = rng.choice(types)
        before = int(df["anomaly_label"].sum())
        _inject_anomaly(df, anomaly_type, rng)
        after = int(df["anomaly_label"].sum())
        injected += max(0, after - before)
        safety_counter += 1

    # Recompute vertical speed after altitude tweaks.
    df["vertical_speed"] = np.gradient(df["altitude"], cfg.sample_interval_s)
    return df


def generate_dataset(
    n_flights: int = 5,
    samples_per_flight: int = 600,
    anomaly_ratio: float = 0.03,
    anomaly_types: Sequence[str] | None = None,
    start_time: datetime | None = None,
    sample_interval_s: float = 1.0,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Generate a multi-flight telemetry dataset.

    Each flight is offset in time so timestamps are unique across the dataset.
    Set seed=None for non-deterministic output.
    """
    rng = np.random.default_rng(seed)
    base_start = start_time or datetime(2026, 1, 1, 10, 0, 0)

    flights: list[pd.DataFrame] = []
    cursor = base_start
    for i in range(n_flights):
        cfg = FlightConfig(
            flight_id=f"FLIGHT_{i + 1:03d}",
            n_samples=samples_per_flight,
            start_time=cursor,
            sample_interval_s=sample_interval_s,
            cruise_altitude=float(rng.uniform(80, 180)),
            cruise_speed=float(rng.uniform(10, 18)),
            noise_scale=float(rng.uniform(0.8, 1.3)),
        )
        df = generate_flight(cfg, anomaly_ratio=anomaly_ratio, anomaly_types=anomaly_types, rng=rng)
        flights.append(df)
        cursor = cursor + timedelta(seconds=samples_per_flight * sample_interval_s + 30)

    return pd.concat(flights, ignore_index=True, copy=False)


if __name__ == "__main__":
    df = generate_dataset()
    print(df.head())
    print(f"Rows: {len(df)} | Anomalies: {int(df['anomaly_label'].sum())}")
