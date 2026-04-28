import pytest

from src import anomaly_detection, model_persistence


def test_save_and_load_bundle(tmp_path, prepared_tiny):
    result = anomaly_detection.detect_isolation_forest(
        prepared_tiny.df, prepared_tiny.feature_matrix, contamination=0.05,
        feature_columns=prepared_tiny.feature_columns,
    )
    path = model_persistence.save_bundle(
        model_name=result.model_name,
        estimator=result.estimator,
        feature_columns=prepared_tiny.feature_columns,
        scaler=prepared_tiny.scaler,
        filename="test_iforest",
        directory=tmp_path,
    )
    assert path.exists()

    bundle = model_persistence.load_bundle(path)
    assert bundle.model_name == "Isolation Forest"
    assert bundle.feature_columns == list(prepared_tiny.feature_columns)
    assert bundle.estimator is not None


def test_list_bundles_returns_saved(tmp_path, prepared_tiny):
    result = anomaly_detection.detect_isolation_forest(
        prepared_tiny.df, prepared_tiny.feature_matrix, contamination=0.05,
        feature_columns=prepared_tiny.feature_columns,
    )
    model_persistence.save_bundle(
        model_name=result.model_name,
        estimator=result.estimator,
        feature_columns=prepared_tiny.feature_columns,
        scaler=prepared_tiny.scaler,
        filename="a",
        directory=tmp_path,
    )
    bundles = model_persistence.list_bundles(directory=tmp_path)
    assert len(bundles) == 1


def test_save_bundle_without_estimator_raises(prepared_tiny):
    with pytest.raises(ValueError):
        model_persistence.save_bundle(
            model_name="Ensemble",
            estimator=None,
            feature_columns=prepared_tiny.feature_columns,
            scaler=prepared_tiny.scaler,
        )
