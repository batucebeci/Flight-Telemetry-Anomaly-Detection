from src import anomaly_detection, model_comparison


def test_compare_without_labels(prepared_tiny):
    result = anomaly_detection.detect_isolation_forest(
        prepared_tiny.df, prepared_tiny.feature_matrix, contamination=0.05,
    )
    table = model_comparison.compare([result])
    assert "Model" in table.columns
    assert "Detected anomalies" in table.columns
    assert "F1-score" not in table.columns


def test_compare_with_labels(prepared_small, small_dataset):
    result = anomaly_detection.detect_isolation_forest(
        prepared_small.df, prepared_small.feature_matrix, contamination=0.05,
    )
    table = model_comparison.compare([result], y_true=small_dataset["anomaly_label"])
    assert {"F1-score", "Precision", "Recall", "Accuracy"}.issubset(table.columns)
