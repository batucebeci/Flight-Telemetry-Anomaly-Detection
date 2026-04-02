"""Build human-readable summaries of detected anomalies."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import CONFIG


@dataclass
class AlertRule:
    """Threshold-based rule fired alongside ML detection."""
    name: str
    column: str
    operator: str        # ">", "<", ">=", "<="
    threshold: float
    severity: str        # "info" | "warning" | "critical"
    message: str


DEFAULT_ALERT_RULES: tuple[AlertRule, ...] = (
    AlertRule("Critical battery", "battery_level", "<", 15.0, "critical",
              "Battery level critically low"),
    AlertRule("High motor temperature", "motor_temperature", ">", 85.0, "critical",
              "Motor temperature exceeds safe limit"),
    AlertRule("Weak signal", "signal_strength", "<", 30.0, "warning",
              "Signal strength degraded"),
    AlertRule("Low GPS satellites", "gps_satellite_count", "<", 5, "warning",
              "GPS fix may be unreliable"),
    AlertRule("Strong wind", "wind_speed", ">", 15.0, "info",
              "High wind detected"),
)


def find_anomaly_windows(df: pd.DataFrame, gap_seconds: int = 5) -> pd.DataFrame:
    """Group consecutive anomaly rows (per flight) into time windows."""
    if "is_anomaly" not in df.columns or df["is_anomaly"].sum() == 0:
        return pd.DataFrame(
            columns=["flight_id", "start_time", "end_time", "duration_s",
                     "row_count", "max_score"]
        )

    work = df[df["is_anomaly"] == 1][
        ["flight_id", "timestamp", "anomaly_score"]
    ].copy()
    work = work.sort_values(["flight_id", "timestamp"]).reset_index(drop=True)
    work["gap"] = (
        work.groupby("flight_id")["timestamp"]
        .diff()
        .dt.total_seconds()
        .gt(gap_seconds)
        .fillna(False)
    )
    work["group_id"] = work.groupby("flight_id")["gap"].cumsum()

    windows = (
        work.groupby(["flight_id", "group_id"])
        .agg(
            start_time=("timestamp", "min"),
            end_time=("timestamp", "max"),
            row_count=("timestamp", "count"),
            max_score=("anomaly_score", "max"),
        )
        .reset_index()
        .drop(columns="group_id")
    )
    windows["duration_s"] = (
        (windows["end_time"] - windows["start_time"]).dt.total_seconds() + 1
    )
    return windows.sort_values("start_time").reset_index(drop=True)


def riskiest_sensors(df: pd.DataFrame, sensor_columns: list[str], top_k: int = 5) -> pd.DataFrame:
    """Sensors whose values deviate the most during detected anomaly rows."""
    if "is_anomaly" not in df.columns or df["is_anomaly"].sum() == 0 or not sensor_columns:
        return pd.DataFrame(columns=["sensor", "mean_abs_zscore", "anomaly_rows"])

    rows = []
    anomaly_mask = df["is_anomaly"] == 1
    for col in sensor_columns:
        if col not in df.columns:
            continue
        series = df[col].astype(float)
        std = series.std()
        if std == 0 or pd.isna(std):
            continue
        z = (series - series.mean()) / std
        rows.append({
            "sensor": col,
            "mean_abs_zscore": float(z[anomaly_mask].abs().mean()),
            "anomaly_rows": int(anomaly_mask.sum()),
        })
    out = pd.DataFrame(rows).sort_values("mean_abs_zscore", ascending=False).head(top_k)
    return out.reset_index(drop=True)


def riskiest_flight(df: pd.DataFrame) -> str | None:
    if "is_anomaly" not in df.columns or "flight_id" not in df.columns:
        return None
    counts = df.groupby("flight_id")["is_anomaly"].sum().sort_values(ascending=False)
    if counts.empty or int(counts.iloc[0]) == 0:
        return None
    return str(counts.index[0])


def human_summary(windows: pd.DataFrame, top_n: int = 5) -> list[str]:
    """Plain-text bullet points for the highest-risk anomaly windows."""
    if windows.empty:
        return ["No anomaly windows detected."]
    top = windows.sort_values("max_score", ascending=False).head(top_n)
    lines = []
    for _, row in top.iterrows():
        lines.append(
            f"Flight {row['flight_id']} showed anomalous behavior between "
            f"{row['start_time']:%H:%M:%S} and {row['end_time']:%H:%M:%S} "
            f"(duration {int(row['duration_s'])}s, peak score {row['max_score']:.3f})."
        )
    return lines


def _check_rule(series: pd.Series, op: str, threshold: float) -> pd.Series:
    if op == ">":
        return series > threshold
    if op == ">=":
        return series >= threshold
    if op == "<":
        return series < threshold
    if op == "<=":
        return series <= threshold
    raise ValueError(f"Unsupported operator: {op}")


def evaluate_alert_rules(
    df: pd.DataFrame,
    rules: tuple[AlertRule, ...] = DEFAULT_ALERT_RULES,
) -> pd.DataFrame:
    """Apply rule-based thresholds and return a fired-alerts dataframe."""
    rows = []
    for rule in rules:
        if rule.column not in df.columns:
            continue
        mask = _check_rule(df[rule.column].astype(float), rule.operator, rule.threshold)
        if not mask.any():
            continue
        sample = df.loc[mask, ["flight_id", "timestamp", rule.column]].head(20)
        for _, r in sample.iterrows():
            rows.append({
                "rule": rule.name,
                "severity": rule.severity,
                "flight_id": r["flight_id"],
                "timestamp": r["timestamp"],
                "column": rule.column,
                "value": float(r[rule.column]),
                "threshold": rule.threshold,
                "message": rule.message,
            })
    if not rows:
        return pd.DataFrame(
            columns=["rule", "severity", "flight_id", "timestamp",
                     "column", "value", "threshold", "message"]
        )
    severity_order = {"critical": 0, "warning": 1, "info": 2}
    out = pd.DataFrame(rows)
    out["__order"] = out["severity"].map(severity_order).fillna(99)
    return out.sort_values(["__order", "timestamp"]).drop(columns="__order").reset_index(drop=True)


def overall_risk_score(df: pd.DataFrame) -> float:
    """Single 0..1 number summarizing flight-set risk.

    Combines anomaly ratio and mean anomaly_score with equal weight.
    """
    if "is_anomaly" not in df.columns or df.empty:
        return 0.0
    ratio = float(df["is_anomaly"].mean())
    score = float(df.get("anomaly_score", pd.Series([0.0])).mean())
    return round(min(1.0, 0.5 * ratio + 0.5 * score), 4)
