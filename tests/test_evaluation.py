import numpy as np
import pandas as pd

from src import anomaly_detection, evaluation


def _run_iforest(prepared):
    return anomaly_detection.detect_isolation_forest(
        prepared.df, prepared.feature_matrix, contamination=0.05,
    )


def test_evaluate_returns_full_report(prepared_small, small_dataset):
    result = _run_iforest(prepared_small)
    report = evaluation.evaluate(result.df, small_dataset["anomaly_label"], model_name="IF")
    assert report.n_rows == len(small_dataset)
    assert 0.0 <= report.roc_auc <= 1.0
    assert 0.0 <= report.pr_auc <= 1.0
    assert 0.0 <= report.best_f1 <= 1.0
    assert report.best_f1 >= report.f1 - 1e-6  # optimal threshold can only improve


def test_alignment_check_passes_when_aligned(prepared_small, small_dataset):
    result = _run_iforest(prepared_small)
    align = evaluation.alignment_check(result.df, small_dataset)
    assert align["len_match"]
    assert align["timestamp_mismatches"] == 0
    assert align["flight_id_mismatches"] == 0
    assert align["label_preserved"]


def test_score_gap_is_positive(prepared_small, small_dataset):
    """Anomalies should score higher than normals on average."""
    result = _run_iforest(prepared_small)
    report = evaluation.evaluate(result.df, small_dataset["anomaly_label"], model_name="IF")
    if small_dataset["anomaly_label"].sum() > 0:
        assert report.score_gap > 0, "Scores should be higher on labelled anomalies"


def test_quality_table(prepared_small, small_dataset):
    result = _run_iforest(prepared_small)
    table = evaluation.quality_table([result], small_dataset["anomaly_label"])
    assert "F1 (current)" in table.columns
    assert "ROC-AUC" in table.columns
    assert "PR-AUC" in table.columns
    assert len(table) == 1


def test_roc_pr_dataframes(prepared_small, small_dataset):
    result = _run_iforest(prepared_small)
    roc_df, pr_df = evaluation.roc_pr_dataframes(result.df, small_dataset["anomaly_label"])
    if small_dataset["anomaly_label"].sum() > 0:
        assert not roc_df.empty
        assert "fpr" in roc_df.columns and "tpr" in roc_df.columns
        assert not pr_df.empty
        assert "precision" in pr_df.columns and "recall" in pr_df.columns


def test_evaluate_raises_on_misaligned_input(prepared_small, small_dataset):
    result = _run_iforest(prepared_small)
    bad_y = small_dataset["anomaly_label"].iloc[:-5].to_numpy()
    import pytest
    with pytest.raises(ValueError):
        evaluation.evaluate(result.df, bad_y)


def test_per_anomaly_type_breakdown(prepared_small, small_dataset):
    result = _run_iforest(prepared_small)
    breakdown = evaluation.per_anomaly_type_breakdown(result.df, small_dataset)
    if "anomaly_type" in small_dataset.columns and (small_dataset["anomaly_type"] != "").any():
        assert "recall" in breakdown.columns
        assert (breakdown["recall"] >= 0).all() and (breakdown["recall"] <= 1).all()
