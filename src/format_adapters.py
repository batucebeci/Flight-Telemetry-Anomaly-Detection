"""Adapters for MAVLink and DJI drone log formats."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


_MAVLINK_FIELD_MAP = {
    "TimeUS": "timestamp_us",
    "time_boot_ms": "time_boot_ms",
    "alt": "altitude",
    "relative_alt": "altitude",
    "vx": "vx",
    "vy": "vy",
    "vz": "vertical_speed",
    "groundspeed": "speed",
    "lat": "latitude",
    "lon": "longitude",
    "voltage_battery": "battery_voltage",
    "battery_remaining": "battery_level",
    "temperature": "motor_temperature",
    "satellites_visible": "gps_satellite_count",
    "rssi": "signal_strength",
}


def parse_mavlink_csv(path: str | Path, flight_id: str | None = None) -> pd.DataFrame:
    raw = pd.read_csv(path)
    keep = {src: dst for src, dst in _MAVLINK_FIELD_MAP.items() if src in raw.columns}
    df = raw[list(keep)].rename(columns=keep)

    if "time_boot_ms" in df.columns:
        df["timestamp"] = pd.to_datetime(df["time_boot_ms"], unit="ms")
    elif "timestamp_us" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp_us"], unit="us")
    else:
        df["timestamp"] = pd.to_datetime(np.arange(len(df)), unit="s")

    # Convert altitude from mm to m (MAVLink GLOBAL_POSITION_INT uses mm).
    if "altitude" in df.columns and df["altitude"].abs().max() > 10_000:
        df["altitude"] = df["altitude"] / 1000.0

    if "latitude" in df.columns and df["latitude"].abs().max() > 90:
        df["latitude"] = df["latitude"] / 1e7
    if "longitude" in df.columns and df["longitude"].abs().max() > 180:
        df["longitude"] = df["longitude"] / 1e7

    df["flight_id"] = flight_id or Path(path).stem
    return df[[c for c in df.columns if c not in {"timestamp_us", "time_boot_ms"}]]


_DJI_FIELD_MAP = {
    "Clock:offsetTime": "elapsed_s",
    "OSD.altitude [ft]": "altitude_ft",
    "OSD.height [ft]": "altitude_ft",
    "OSD.hSpeed [MPH]": "speed_mph",
    "OSD.vpsHeight [ft]": "altitude_ft",
    "BATTERY.chargeLevel [%]": "battery_level",
    "BATTERY.temperature [°C]": "motor_temperature",
    "OSD.latitude": "latitude",
    "OSD.longitude": "longitude",
    "GPS:Long": "longitude",
    "GPS:Lat": "latitude",
    "GPS:numSats": "gps_satellite_count",
    "RC.downlinkSignal": "signal_strength",
}


def parse_dji_txt(path: str | Path, flight_id: str | None = None,
                  start: str | pd.Timestamp = "2026-01-01T10:00:00") -> pd.DataFrame:
    raw = pd.read_csv(path)
    keep = {src: dst for src, dst in _DJI_FIELD_MAP.items() if src in raw.columns}
    df = raw[list(keep)].rename(columns=keep)

    if "altitude_ft" in df.columns:
        df["altitude"] = df["altitude_ft"] * 0.3048
    if "speed_mph" in df.columns:
        df["speed"] = df["speed_mph"] * 0.44704

    if "elapsed_s" in df.columns:
        start_ts = pd.to_datetime(start)
        df["timestamp"] = start_ts + pd.to_timedelta(df["elapsed_s"], unit="s")
    else:
        df["timestamp"] = pd.to_datetime(np.arange(len(df)), unit="s") + pd.to_datetime(start)

    df["flight_id"] = flight_id or Path(path).stem
    cols = ["timestamp", "flight_id", "altitude", "speed", "battery_level",
            "motor_temperature", "latitude", "longitude", "gps_satellite_count",
            "signal_strength"]
    return df[[c for c in cols if c in df.columns]]
