"""Per-anomaly feature contribution analysis.

Rather than pulling in heavy SHAP/LIME dependencies, this module uses a fast
z-score based attribution: for each anomalous row, each feature's deviation
from the population mean (in units of the population std-dev) is the
contribution. Top contributors are surfaced row-by-row so users can answer
"why was this flagged?".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .logger import get_logger


log = get_logger(__name__)


def feature_zscores(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Standardized signed deviations for every feature column."""
    if not feature_columns:
        return pd.DataFrame(index=df.index)
    matrix = df[feature_columns].to_numpy(dtype=float)
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    z = (matrix - mean) / std
    return pd.DataFrame(z, columns=feature_columns, index=df.index)


def top_feature_contributors(
    df: pd.DataFrame,
    feature_columns: list[str],
    top_k: int = 3,
) -> pd.DataFrame:
    """For each anomaly row, return the top-k features by |z-score|.

    Vectorized: one ``argpartition`` across all anomaly rows replaces the
    per-row Python loop, ~10× faster on multi-thousand-row datasets.
    """
    if "is_anomaly" not in df.columns or df["is_anomaly"].sum() == 0 or not feature_columns:
        return pd.DataFrame(
            columns=["flight_id", "timestamp", "anomaly_score", "rank",
                     "feature", "z_score", "feature_value"]
        )

    z = feature_zscores(df, feature_columns)
    anomaly_mask = (df["is_anomaly"] == 1).to_numpy()
    if not anomaly_mask.any():
        return pd.DataFrame(
            columns=["flight_id", "timestamp", "anomaly_score", "rank",
                     "feature", "z_score", "feature_value"]
        )

    z_arr = z.to_numpy()[anomaly_mask]
    abs_z = np.abs(z_arr)
    k = min(top_k, abs_z.shape[1])
    # argpartition on the negated abs values isolates the top-k (unordered)
    partial = np.argpartition(-abs_z, k - 1, axis=1)[:, :k]
    # sort just those k indices per row so 'rank' columns are meaningful
    rows_idx = np.arange(partial.shape[0])[:, None]
    ordered = np.take_along_axis(
        partial,
        np.argsort(-abs_z[rows_idx, partial], axis=1),
        axis=1,
    )

    anomaly_df = df.loc[anomaly_mask]
    val_arr = anomaly_df[feature_columns].to_numpy()
    feat_names = np.asarray(feature_columns)
    n_anom = len(anomaly_df)
    flight_ids = (anomaly_df["flight_id"].to_numpy()
                  if "flight_id" in anomaly_df.columns else np.full(n_anom, "—"))
    timestamps = (anomaly_df["timestamp"].to_numpy()
                  if "timestamp" in anomaly_df.columns else np.full(n_anom, None))
    scores = (anomaly_df["anomaly_score"].to_numpy()
              if "anomaly_score" in anomaly_df.columns else np.zeros(n_anom))

    # Build the long-format frame in one shot
    repeated_idx = np.repeat(np.arange(n_anom), k)
    feat_cols = ordered.reshape(-1)
    return pd.DataFrame({
        "flight_id": np.repeat(flight_ids, k),
        "timestamp": np.repeat(timestamps, k),
        "anomaly_score": np.repeat(scores, k),
        "rank": np.tile(np.arange(1, k + 1), n_anom),
        "feature": feat_names[feat_cols],
        "z_score": z_arr[repeated_idx, feat_cols],
        "feature_value": val_arr[repeated_idx, feat_cols],
    })


def global_feature_importance(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Average |z-score| of each feature across anomaly rows — descending."""
    if "is_anomaly" not in df.columns or df["is_anomaly"].sum() == 0 or not feature_columns:
        return pd.DataFrame(columns=["feature", "mean_abs_zscore"])

    z = feature_zscores(df, feature_columns)
    importance = z.loc[df["is_anomaly"] == 1].abs().mean().sort_values(ascending=False)
    return pd.DataFrame({
        "feature": importance.index,
        "mean_abs_zscore": importance.values.round(4),
    })


def explain_row(
    df: pd.DataFrame,
    feature_columns: list[str],
    row_index: int,
    top_k: int = 5,
) -> pd.DataFrame:
    """Detailed explanation for a single row index."""
    z = feature_zscores(df, feature_columns)
    if row_index not in z.index:
        return pd.DataFrame(columns=["feature", "value", "z_score"])
    row_z = z.loc[row_index].abs().sort_values(ascending=False).head(top_k)
    return pd.DataFrame({
        "feature": row_z.index,
        "value": [float(df.at[row_index, f]) for f in row_z.index],
        "z_score": [float(z.at[row_index, f]) for f in row_z.index],
    })
