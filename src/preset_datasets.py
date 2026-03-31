"""Curated preset datasets demonstrating different operational scenarios."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from . import synthetic_data_generator as sdg
from .config import CONFIG
from .logger import get_logger


log = get_logger(__name__)


@dataclass
class PresetMetadata:
    id: str
    name: str
    description: str
    difficulty: str            # "easy" | "medium" | "hard"
    n_flights: int
    samples_per_flight: int
    anomaly_ratio: float
    showcases: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _mark_anomaly(df: pd.DataFrame, mask: pd.Series, anomaly_type: str) -> None:
    """Tag rows under ``mask`` with an anomaly label/type (additive)."""
    df.loc[mask, "anomaly_label"] = 1
    existing = df.loc[mask, "anomaly_type"]
    df.loc[mask, "anomaly_type"] = np.where(
        existing.eq(""), anomaly_type, existing + "|" + anomaly_type,
    )


def _inject_segment(df: pd.DataFrame, flight_id: str,
                    start_frac: float, end_frac: float) -> pd.Series:
    """Return a boolean mask covering [start_frac, end_frac) of a flight."""
    flight_mask = df["flight_id"] == flight_id
    indices = df.index[flight_mask]
    if len(indices) == 0:
        return pd.Series(False, index=df.index)
    start = int(len(indices) * start_frac)
    end = int(len(indices) * end_frac)
    target = set(indices[start:end].tolist())
    return df.index.isin(target)


def _base_dataset(n_flights: int, samples: int, anomaly_ratio: float, seed: int,
                  base_start: datetime | None = None) -> pd.DataFrame:
    return sdg.generate_dataset(
        n_flights=n_flights,
        samples_per_flight=samples,
        anomaly_ratio=anomaly_ratio,
        start_time=base_start,
        seed=seed,
    )


# ----------------------------------------------------------------------------
# Preset generators
# ----------------------------------------------------------------------------

def _gen_clean_cruise() -> pd.DataFrame:
    """Single nominal flight — useful as a reference baseline."""
    return _base_dataset(n_flights=1, samples=720, anomaly_ratio=0.0, seed=1001)


def _gen_battery_decay() -> pd.DataFrame:
    """Long endurance — aging battery that decays faster than expected."""
    df = _base_dataset(n_flights=2, samples=1500, anomaly_ratio=0.0, seed=1002)
    rng = np.random.default_rng(1002)
    for flight_id in df["flight_id"].unique():
        mask = df["flight_id"] == flight_id
        rows = mask.sum()
        accelerated = np.linspace(0, 12, rows) + rng.normal(0, 0.3, rows)
        df.loc[mask, "battery_level"] = (df.loc[mask, "battery_level"] - accelerated).clip(0, 100)
        decay_window = _inject_segment(df, flight_id, 0.55, 1.0)
        _mark_anomaly(df, decay_window & mask, "battery_decay")
    return df


def _gen_motor_failure() -> pd.DataFrame:
    """Mid-flight motor overheating cascade — temp climbs then fails."""
    df = _base_dataset(n_flights=2, samples=600, anomaly_ratio=0.0, seed=1003)
    rng = np.random.default_rng(1003)
    for flight_id in df["flight_id"].unique():
        cascade = _inject_segment(df, flight_id, 0.4, 0.8)
        ramp = np.linspace(0, 45, int(cascade.sum())) + rng.normal(0, 1.5, int(cascade.sum()))
        df.loc[cascade, "motor_temperature"] = df.loc[cascade, "motor_temperature"].to_numpy() + ramp
        df.loc[cascade, "acceleration_z"] += rng.normal(0, 2.0, int(cascade.sum()))
        df.loc[cascade, "speed"] *= 0.85
        _mark_anomaly(df, cascade, "motor_temperature_spike")
    return df


def _gen_gps_jamming() -> pd.DataFrame:
    """Urban canyon — satellites drop, position jumps repeatedly."""
    df = _base_dataset(n_flights=1, samples=800, anomaly_ratio=0.0, seed=1004)
    rng = np.random.default_rng(1004)
    flight_id = df["flight_id"].iloc[0]
    for start in (0.2, 0.5, 0.8):
        win = _inject_segment(df, flight_id, start, start + 0.05)
        df.loc[win, "gps_satellite_count"] = rng.integers(0, 4, int(win.sum()))
        df.loc[win, "latitude"] += rng.normal(0, 0.005, int(win.sum()))
        df.loc[win, "longitude"] += rng.normal(0, 0.005, int(win.sum()))
        _mark_anomaly(df, win, "gps_jump|satellite_drop")
    return df


def _gen_storm_encounter() -> pd.DataFrame:
    """High wind, turbulence — acceleration spikes and altitude oscillation."""
    df = _base_dataset(n_flights=2, samples=600, anomaly_ratio=0.0, seed=1005)
    rng = np.random.default_rng(1005)
    for flight_id in df["flight_id"].unique():
        storm = _inject_segment(df, flight_id, 0.3, 0.7)
        n = int(storm.sum())
        df.loc[storm, "wind_speed"] = rng.uniform(15, 28, n)
        df.loc[storm, "acceleration_x"] += rng.normal(0, 2.5, n)
        df.loc[storm, "acceleration_y"] += rng.normal(0, 2.5, n)
        df.loc[storm, "acceleration_z"] += rng.normal(0, 3.0, n)
        df.loc[storm, "altitude"] += rng.normal(0, 6, n)
        _mark_anomaly(df, storm, "acceleration_spike")
    return df


def _gen_swarm_operation() -> pd.DataFrame:
    """12 flights in parallel — useful for multi-flight comparison views."""
    return _base_dataset(n_flights=12, samples=400, anomaly_ratio=0.04, seed=1006)


def _gen_mountain_survey() -> pd.DataFrame:
    """Altitude varies dramatically, cold weather affects battery + motor."""
    df = _base_dataset(n_flights=2, samples=900, anomaly_ratio=0.0, seed=1007)
    rng = np.random.default_rng(1007)
    for flight_id in df["flight_id"].unique():
        mask = df["flight_id"] == flight_id
        rows = mask.sum()
        # Add sinusoidal altitude variation reflecting ridge crossings
        wave = 300 * np.sin(np.linspace(0, 4 * np.pi, rows))
        df.loc[mask, "altitude"] = (df.loc[mask, "altitude"] + wave).clip(0, None)
        df.loc[mask, "battery_drop_rate"] = 1.2  # cold drains faster
        df.loc[mask, "motor_temperature"] -= rng.uniform(8, 14)
        # Add a real anomaly window for crash-test purposes
        anomaly = _inject_segment(df, flight_id, 0.45, 0.55)
        df.loc[anomaly, "altitude"] -= 80
        _mark_anomaly(df, anomaly, "altitude_drop")
    return df


def _gen_cargo_delivery() -> pd.DataFrame:
    """Hover, descent, payload release, ascent — multi-phase mission."""
    df = _base_dataset(n_flights=3, samples=500, anomaly_ratio=0.0, seed=1008)
    rng = np.random.default_rng(1008)
    for flight_id in df["flight_id"].unique():
        mask = df["flight_id"] == flight_id
        rows = mask.sum()
        # Force a hover-then-descend-then-ascend altitude profile
        seg = rows // 5
        new_alt = np.concatenate([
            np.linspace(0, 60, seg),                    # climb
            np.full(seg, 60),                           # transit
            np.linspace(60, 5, seg),                    # descend
            np.full(seg, 5),                            # hover at delivery
            np.linspace(5, 0, rows - 4 * seg),          # land
        ])[:rows]
        df.loc[mask, "altitude"] = new_alt + rng.normal(0, 1.0, rows)
        df.loc[mask, "speed"] = np.where(new_alt < 10, 0.3, df.loc[mask, "speed"].to_numpy())
        # Inject a payload-release anomaly window
        release = _inject_segment(df, flight_id, 0.6, 0.65)
        df.loc[release, "acceleration_z"] -= 5.0
        _mark_anomaly(df, release, "acceleration_spike")
    return df


def _gen_compound_failure() -> pd.DataFrame:
    """Cascading multi-fault scenario — drift, spike, dropout in succession."""
    df = _base_dataset(n_flights=3, samples=700, anomaly_ratio=0.0, seed=1009)
    rng = np.random.default_rng(1009)
    fl = sorted(df["flight_id"].unique())

    # Flight 1: sensor drift on motor temperature
    f1 = df["flight_id"] == fl[0]
    rows = f1.sum()
    drift_curve = np.linspace(0, 35, rows)
    df.loc[f1, "motor_temperature"] += drift_curve
    drift_segment = _inject_segment(df, fl[0], 0.5, 1.0)
    _mark_anomaly(df, drift_segment, "motor_drift")

    # Flight 2: stuck signal_strength then sudden recovery
    f2 = df["flight_id"] == fl[1]
    stuck = _inject_segment(df, fl[1], 0.3, 0.55)
    df.loc[stuck, "signal_strength"] = 12
    _mark_anomaly(df, stuck, "signal_loss")

    # Flight 3: GPS dropout + acceleration spike together
    drop = _inject_segment(df, fl[2], 0.4, 0.5)
    df.loc[drop, "gps_satellite_count"] = rng.integers(0, 3, int(drop.sum()))
    df.loc[drop, "acceleration_z"] += rng.normal(0, 5.0, int(drop.sum()))
    _mark_anomaly(df, drop, "satellite_drop|acceleration_spike")

    return df


def _gen_long_endurance() -> pd.DataFrame:
    """4-hour-equivalent flight — sensor drift accumulates slowly."""
    df = _base_dataset(n_flights=1, samples=3000, anomaly_ratio=0.0, seed=1010)
    flight_id = df["flight_id"].iloc[0]
    rows = len(df)
    rng = np.random.default_rng(1010)
    # Slow drift on heading sensor
    drift = np.linspace(0, 25, rows) + rng.normal(0, 0.5, rows)
    df["heading"] = (df["heading"] + drift) % 360
    df["motor_temperature"] += np.linspace(0, 15, rows)
    df["battery_level"] = np.clip(df["battery_level"] - np.linspace(0, 8, rows), 0, 100)
    late = _inject_segment(df, flight_id, 0.85, 1.0)
    _mark_anomaly(df, late, "battery_drop")
    return df


# ----------------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------------

_PRESETS: dict[str, tuple[PresetMetadata, Callable[[], pd.DataFrame]]] = {
    "clean_cruise": (
        PresetMetadata(
            id="clean_cruise",
            name="Clean Cruise (baseline)",
            description="Single nominal flight with no injected anomalies — "
                        "use to validate that detectors don't false-positive on healthy data.",
            difficulty="easy",
            n_flights=1, samples_per_flight=720, anomaly_ratio=0.0,
            showcases=["false-positive rate", "feature engineering"],
        ),
        _gen_clean_cruise,
    ),
    "battery_decay": (
        PresetMetadata(
            id="battery_decay",
            name="Battery Decay",
            description="Two flights where the battery drains 30% faster than expected. "
                        "Anomalies cluster in the second half of each flight.",
            difficulty="medium",
            n_flights=2, samples_per_flight=1500, anomaly_ratio=0.20,
            showcases=["concept drift", "maintenance engine", "fault typology"],
        ),
        _gen_battery_decay,
    ),
    "motor_failure": (
        PresetMetadata(
            id="motor_failure",
            name="Motor Overheat Cascade",
            description="Motor temperature ramps from cruise to critical, "
                        "vibration spikes, speed drops. Classic mechanical failure pattern.",
            difficulty="medium",
            n_flights=2, samples_per_flight=600, anomaly_ratio=0.40,
            showcases=["alert rules", "maintenance recommendations", "explainability"],
        ),
        _gen_motor_failure,
    ),
    "gps_jamming": (
        PresetMetadata(
            id="gps_jamming",
            name="GPS Jamming / Urban Canyon",
            description="Three windows of GPS satellite loss with simultaneous "
                        "position jumps. Stresses geospatial features.",
            difficulty="medium",
            n_flights=1, samples_per_flight=800, anomaly_ratio=0.15,
            showcases=["haversine speed mismatch", "alert rules", "GPS-specific anomalies"],
        ),
        _gen_gps_jamming,
    ),
    "storm_encounter": (
        PresetMetadata(
            id="storm_encounter",
            name="Storm Encounter",
            description="High wind + turbulence in the middle of two flights. "
                        "Acceleration magnitude features should light up.",
            difficulty="hard",
            n_flights=2, samples_per_flight=600, anomaly_ratio=0.40,
            showcases=["FFT spectral energy", "weather context", "Page-Hinkley drift"],
        ),
        _gen_storm_encounter,
    ),
    "swarm_operation": (
        PresetMetadata(
            id="swarm_operation",
            name="Swarm Operation (12 drones)",
            description="A dozen flights running together with realistic per-flight "
                        "variation and ~4% scattered anomalies.",
            difficulty="easy",
            n_flights=12, samples_per_flight=400, anomaly_ratio=0.04,
            showcases=["multi-flight comparison", "per-flight aggregation", "registry"],
        ),
        _gen_swarm_operation,
    ),
    "mountain_survey": (
        PresetMetadata(
            id="mountain_survey",
            name="Mountain Survey",
            description="Two flights with dramatic altitude oscillation and cold "
                        "weather effects. Tests phase detection robustness.",
            difficulty="medium",
            n_flights=2, samples_per_flight=900, anomaly_ratio=0.10,
            showcases=["flight phase detection", "altitude features", "3D trajectory"],
        ),
        _gen_mountain_survey,
    ),
    "cargo_delivery": (
        PresetMetadata(
            id="cargo_delivery",
            name="Cargo Delivery Mission",
            description="Three multi-phase missions: climb → transit → descend → "
                        "hover → release → ascend → land. Tests hover detection.",
            difficulty="medium",
            n_flights=3, samples_per_flight=500, anomaly_ratio=0.05,
            showcases=["flight phase split", "hover analysis", "payload release"],
        ),
        _gen_cargo_delivery,
    ),
    "compound_failure": (
        PresetMetadata(
            id="compound_failure",
            name="Compound Failure (multi-fault)",
            description="Each of three flights exhibits a different fault archetype: "
                        "drift, stuck sensor, and simultaneous GPS+vibration anomaly.",
            difficulty="hard",
            n_flights=3, samples_per_flight=700, anomaly_ratio=0.20,
            showcases=["fault typology classifier", "ensemble detection",
                       "SHAP explainability"],
        ),
        _gen_compound_failure,
    ),
    "long_endurance": (
        PresetMetadata(
            id="long_endurance",
            name="Long Endurance (4 hours)",
            description="Single 3000-sample mission with slow heading drift, "
                        "motor warm-up creep, and end-of-mission battery anomaly.",
            difficulty="hard",
            n_flights=1, samples_per_flight=3000, anomaly_ratio=0.15,
            showcases=["concept drift", "PSI", "online learning",
                       "long-window rolling features"],
        ),
        _gen_long_endurance,
    ),
}


def list_presets() -> list[PresetMetadata]:
    """Return metadata for every available preset."""
    return [meta for meta, _ in _PRESETS.values()]


def get_metadata(preset_id: str) -> PresetMetadata:
    if preset_id not in _PRESETS:
        raise KeyError(f"Unknown preset '{preset_id}'. "
                       f"Available: {sorted(_PRESETS)}")
    return _PRESETS[preset_id][0]


def load_preset(preset_id: str) -> pd.DataFrame:
    """Build and return the dataset for the given preset id."""
    if preset_id not in _PRESETS:
        raise KeyError(f"Unknown preset '{preset_id}'. "
                       f"Available: {sorted(_PRESETS)}")
    meta, generator = _PRESETS[preset_id]
    log.info("Loading preset: %s", meta.name)
    df = generator()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values(["flight_id", "timestamp"]).reset_index(drop=True)


def materialize_all(directory: str | None = None,
                    fmt: str = "csv") -> list[str]:
    """Write every preset to disk for instant loading from the UI.

    Returns the list of resolved file paths.
    """
    target = CONFIG.paths.data_dir / "samples"
    if directory:
        from pathlib import Path
        target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for preset_id in _PRESETS:
        df = load_preset(preset_id)
        if fmt == "parquet":
            path = target / f"{preset_id}.parquet"
            df.to_parquet(path, index=False)
        else:
            path = target / f"{preset_id}.csv"
            df.to_csv(path, index=False)
        written.append(str(path))
        log.info("Wrote preset %s -> %s (%d rows)", preset_id, path, len(df))
    return written


def preset_summary_table() -> pd.DataFrame:
    """Human-readable table of every preset — used by the UI."""
    rows = []
    for meta in list_presets():
        rows.append({
            "id": meta.id,
            "name": meta.name,
            "difficulty": meta.difficulty,
            "flights": meta.n_flights,
            "samples/flight": meta.samples_per_flight,
            "anomaly ratio": meta.anomaly_ratio,
            "showcases": ", ".join(meta.showcases),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    paths = materialize_all()
    print(f"Wrote {len(paths)} preset files.")
