"""Compare anomaly detection models against ground truth labels."""

from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .anomaly_detection import AnomalyResult


def compare(results: Iterable[AnomalyResult], y_true: pd.Series | None = None) -> pd.DataFrame:
    """Build a side-by-side comparison table.

    If `y_true` is provided (i.e. dataset has the `anomaly_label` column),
    precision/recall/F1/accuracy/confusion-matrix counts are populated. Otherwise
    only model name, anomaly count and ratio are returned.
    """
    rows: list[dict] = []
    for res in results:
        row = {
            "Model": res.model_name,
            "Detected anomalies": res.anomaly_count,
            "Anomaly ratio": round(res.anomaly_ratio, 4),
        }
        if y_true is not None:
            y_pred = res.df["is_anomaly"].astype(int).to_numpy()
            y = y_true.astype(int).to_numpy()
            tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
            row.update(
                {
                    "Accuracy": round(accuracy_score(y, y_pred), 4),
                    "Precision": round(precision_score(y, y_pred, zero_division=0), 4),
                    "Recall": round(recall_score(y, y_pred, zero_division=0), 4),
                    "F1-score": round(f1_score(y, y_pred, zero_division=0), 4),
                    "True positives": int(tp),
                    "False positives": int(fp),
                    "False negatives": int(fn),
                    "True negatives": int(tn),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)
