"""Model quality diagnostics: ROC-AUC, PR-AUC, best-F1, alignment checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class QualityReport:
    model_name: str
    n_rows: int
    n_true_positives: int
    true_rate: float
    detected_rate: float
    # Threshold-bound metrics (using model's own is_anomaly column)
    f1: float
    precision: float
    recall: float
    accuracy: float
    # Threshold-free metrics (using anomaly_score)
    roc_auc: float
    pr_auc: float
    # Best achievable F1 by sweeping threshold on score
    best_f1: float
    best_f1_threshold: float
    best_f1_precision: float
    best_f1_recall: float
    # Sanity / alignment
    score_mean_anomaly: float
    score_mean_normal: float
    score_gap: float        # mean(anomaly) - mean(normal) — should be > 0


def _safe(fn, *args, default=float("nan")):
    try:
        return float(fn(*args))
    except (ValueError, IndexError):
        return default


def evaluate(result_df: pd.DataFrame, y_true: np.ndarray | pd.Series,
             model_name: str = "model") -> QualityReport:
    """Compute the full quality report for a single model's output."""
    if "anomaly_score" not in result_df.columns or "is_anomaly" not in result_df.columns:
        raise ValueError("result_df must have anomaly_score and is_anomaly columns")

    y = np.asarray(y_true, dtype=int)
    y_pred = result_df["is_anomaly"].to_numpy(dtype=int)
    scores = result_df["anomaly_score"].to_numpy(dtype=float)

    if len(y) != len(y_pred):
        raise ValueError(
            f"Row count mismatch: y_true has {len(y)}, result has {len(y_pred)}"
        )

    # If there are no positives or no negatives, AUC is undefined.
    has_both_classes = (y.min() == 0 and y.max() == 1)

    roc_auc = _safe(roc_auc_score, y, scores) if has_both_classes else float("nan")
    pr_auc = _safe(average_precision_score, y, scores) if has_both_classes else float("nan")

    # Sweep threshold to find best F1
    best_f1 = 0.0
    best_thr = 0.5
    best_p = 0.0
    best_r = 0.0
    if has_both_classes:
        prec, rec, thr = precision_recall_curve(y, scores)
        denom = prec + rec
        with np.errstate(divide="ignore", invalid="ignore"):
            f1_curve = np.where(denom > 0, 2 * prec * rec / np.where(denom > 0, denom, 1), 0.0)
        idx = int(np.argmax(f1_curve))
        best_f1 = float(f1_curve[idx])
        best_thr = float(thr[min(idx, len(thr) - 1)]) if len(thr) else 0.5
        best_p = float(prec[idx])
        best_r = float(rec[idx])

    anomaly_mask = y == 1
    return QualityReport(
        model_name=model_name,
        n_rows=len(y),
        n_true_positives=int(anomaly_mask.sum()),
        true_rate=float(anomaly_mask.mean()),
        detected_rate=float(y_pred.mean()),
        f1=_safe(f1_score, y, y_pred),
        precision=_safe(precision_score, y, y_pred, default=0.0),
        recall=_safe(recall_score, y, y_pred, default=0.0),
        accuracy=float((y == y_pred).mean()),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        best_f1=best_f1,
        best_f1_threshold=best_thr,
        best_f1_precision=best_p,
        best_f1_recall=best_r,
        score_mean_anomaly=float(scores[anomaly_mask].mean()) if anomaly_mask.any() else float("nan"),
        score_mean_normal=float(scores[~anomaly_mask].mean()) if (~anomaly_mask).any() else float("nan"),
        score_gap=float(
            scores[anomaly_mask].mean() - scores[~anomaly_mask].mean()
        ) if anomaly_mask.any() and (~anomaly_mask).any() else float("nan"),
    )


def quality_table(results, y_true) -> pd.DataFrame:
    """Run ``evaluate`` for a list of AnomalyResult objects and tabulate."""
    rows = []
    for res in results:
        report = evaluate(res.df, y_true, model_name=res.model_name)
        rows.append({
            "Model": report.model_name,
            "F1 (current)": round(report.f1, 3),
            "F1 (best @ optimal thr)": round(report.best_f1, 3),
            "Precision": round(report.precision, 3),
            "Recall": round(report.recall, 3),
            "ROC-AUC": round(report.roc_auc, 3),
            "PR-AUC": round(report.pr_auc, 3),
            "Score gap (anom − normal)": round(report.score_gap, 3),
            "True rate": round(report.true_rate, 3),
            "Detected rate": round(report.detected_rate, 3),
        })
    return pd.DataFrame(rows).sort_values("F1 (best @ optimal thr)", ascending=False).reset_index(drop=True)


def per_anomaly_type_breakdown(
    result_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> pd.DataFrame:
    """Per-anomaly-type recall — useful when the synthetic generator injects
    multiple kinds (motor_temperature_spike, gps_jump, signal_loss, …).
    """
    if "anomaly_type" not in full_df.columns or "is_anomaly" not in result_df.columns:
        return pd.DataFrame()

    out = []
    grouped = full_df.assign(_pred=result_df["is_anomaly"].to_numpy()).copy()
    grouped["anomaly_type"] = grouped["anomaly_type"].fillna("").astype(str)
    for atype, sub in grouped[grouped["anomaly_type"].ne("")].groupby("anomaly_type"):
        out.append({
            "anomaly_type": atype,
            "total_rows": len(sub),
            "detected": int(sub["_pred"].sum()),
            "recall": round(float(sub["_pred"].mean()), 3),
        })
    return pd.DataFrame(out).sort_values("recall", ascending=False).reset_index(drop=True)


def alignment_check(result_df: pd.DataFrame, source_df: pd.DataFrame) -> dict:
    """Verify row alignment between detector output and input dataframe."""
    n = min(len(result_df), len(source_df))
    info = {
        "len_match": len(result_df) == len(source_df),
        "len_result": len(result_df),
        "len_source": len(source_df),
        "timestamp_mismatches": 0,
        "flight_id_mismatches": 0,
        "label_preserved": True,
    }
    if "timestamp" in result_df.columns and "timestamp" in source_df.columns:
        info["timestamp_mismatches"] = int(
            (result_df["timestamp"].iloc[:n].to_numpy()
             != source_df["timestamp"].iloc[:n].to_numpy()).sum()
        )
    if "flight_id" in result_df.columns and "flight_id" in source_df.columns:
        info["flight_id_mismatches"] = int(
            (result_df["flight_id"].iloc[:n].to_numpy()
             != source_df["flight_id"].iloc[:n].to_numpy()).sum()
        )
    if "anomaly_label" in result_df.columns and "anomaly_label" in source_df.columns:
        info["label_preserved"] = bool((
            result_df["anomaly_label"].iloc[:n].to_numpy()
            == source_df["anomaly_label"].iloc[:n].to_numpy()
        ).all())
    return info


def roc_pr_dataframes(
    result_df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (roc_df, pr_df) ready for plotting."""
    if "anomaly_score" not in result_df.columns:
        return pd.DataFrame(), pd.DataFrame()
    y = np.asarray(y_true, dtype=int)
    scores = result_df["anomaly_score"].to_numpy(dtype=float)
    if y.min() == y.max():
        return pd.DataFrame(), pd.DataFrame()

    fpr, tpr, _ = roc_curve(y, scores)
    prec, rec, _ = precision_recall_curve(y, scores)
    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr})
    pr_df = pd.DataFrame({"recall": rec, "precision": prec})
    return roc_df, pr_df
