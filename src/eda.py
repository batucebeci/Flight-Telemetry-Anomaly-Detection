"""Exploratory data analysis helpers."""

from __future__ import annotations

import pandas as pd


def sensor_summary(df: pd.DataFrame, sensor_columns: list[str]) -> pd.DataFrame:
    if not sensor_columns:
        return pd.DataFrame()
    summary = df[sensor_columns].agg(["mean", "min", "max", "std", "median"]).T
    summary.columns = ["mean", "min", "max", "std", "median"]
    return summary.round(3)


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    missing = df.isna().sum()
    ratio = df.isna().mean()
    out = pd.DataFrame({"missing_count": missing, "missing_ratio": ratio.round(4)})
    return out[out["missing_count"] > 0].sort_values("missing_count", ascending=False)


def per_flight_stats(df: pd.DataFrame, sensor_columns: list[str]) -> pd.DataFrame:
    if "flight_id" not in df.columns or not sensor_columns:
        return pd.DataFrame()
    grouped = df.groupby("flight_id")[sensor_columns].agg(["mean", "min", "max"]).round(3)
    grouped.columns = ["__".join(col) for col in grouped.columns]
    return grouped.reset_index()
