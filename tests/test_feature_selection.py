import numpy as np

from src import feature_selection


def test_variance_threshold_drops_constants(prepared_small):
    matrix = prepared_small.feature_matrix.copy()
    cols = list(prepared_small.feature_columns)
    matrix[:, 0] = 0.0  # constant column
    keep, table = feature_selection.variance_threshold_selection(matrix, cols)
    assert cols[0] not in keep
    assert len(keep) == len(cols) - 1


def test_mutual_info_selection_returns_top_k(prepared_small, small_dataset):
    y = small_dataset["anomaly_label"].astype(int).to_numpy()
    keep, table = feature_selection.mutual_info_selection(
        prepared_small.feature_matrix, prepared_small.feature_columns, y, top_k=10,
    )
    assert len(keep) <= 10
    assert "feature" in table.columns


def test_auto_select_without_labels(prepared_small):
    keep, table = feature_selection.auto_select(
        prepared_small.feature_matrix, prepared_small.feature_columns, y=None, top_k=15,
    )
    assert len(keep) <= 15
    assert not table.empty
