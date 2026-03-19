"""Flight phase segmentation: takeoff / cruise / hover / landing / ground."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


Phase = Literal["takeoff", "cruise", "hover", "landing", "ground"]
PHASES: tuple[Phase, ...] = ("ground", "takeoff", "cruise", "hover", "landing")


def detect_phases(
    df: pd.DataFrame,
    altitude_col: str = "altitude",
    vertical_speed_col: str = "vertical_speed",
    speed_col: str = "speed",
    ground_threshold: float = 5.0,
    climb_threshold: float = 0.5,
) -> pd.DataFrame:
    """Tag each row with a ``flight_phase`` label, within-flight.

    Heuristics:
    - altitude < ground_threshold → ground
    - vertical_speed > climb_threshold AND altitude rising → takeoff
    - vertical_speed < -climb_threshold AND altitude falling → landing
    - |vertical_speed| < climb_threshold AND speed < 1 → hover
    - otherwise → cruise
    """
    df = df.copy()
    if altitude_col not in df.columns:
        df["flight_phase"] = "cruise"
        return df

    alt = df[altitude_col].astype(float)
    vs = (df[vertical_speed_col].astype(float)
          if vertical_speed_col in df.columns
          else df.groupby("flight_id", sort=False)[altitude_col].diff().fillna(0))
    speed = df[speed_col].astype(float) if speed_col in df.columns else pd.Series(0.0, index=df.index)

    phase = np.full(len(df), "cruise", dtype=object)
    phase[alt < ground_threshold] = "ground"
    phase[(vs > climb_threshold) & (alt >= ground_threshold)] = "takeoff"
    phase[(vs < -climb_threshold) & (alt >= ground_threshold)] = "landing"
    phase[(np.abs(vs) < climb_threshold) & (speed < 1.0) & (alt >= ground_threshold)] = "hover"
    df["flight_phase"] = phase
    return df


def phase_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "flight_phase" not in df.columns:
        return pd.DataFrame(columns=["phase", "rows"])
    counts = df["flight_phase"].value_counts()
    return pd.DataFrame({"phase": counts.index.astype(str), "rows": counts.values})


def split_by_phase(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Group a tagged frame into per-phase sub-frames."""
    if "flight_phase" not in df.columns:
        return {"cruise": df}
    return {phase: group for phase, group in df.groupby("flight_phase")}


def phase_aware_detection(
    df: pd.DataFrame,
    feature_columns: list[str],
    detector_fn,
    contamination: float = 0.03,
) -> pd.DataFrame:
    """Run a detector per phase and stitch the results back together."""
    tagged = detect_phases(df) if "flight_phase" not in df.columns else df
    pieces = []
    for phase, sub in tagged.groupby("flight_phase"):
        if len(sub) < 20:
            sub = sub.copy()
            sub["anomaly_score"] = 0.0
            sub["is_anomaly"] = 0
            sub["risk_level"] = "Low"
            pieces.append(sub)
            continue
        matrix = sub[feature_columns].to_numpy(dtype=float)
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        result = detector_fn(sub, matrix, contamination=contamination)
        pieces.append(result.df)
    return pd.concat(pieces).sort_index()
