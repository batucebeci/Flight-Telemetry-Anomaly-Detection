import pytest

from src import anomaly_detection


@pytest.mark.parametrize("model_name", [
    "Isolation Forest",
    "Local Outlier Factor",
    "DBSCAN",
    "Autoencoder",
])
def test_each_detector_produces_results(prepared_tiny, model_name):
    result = anomaly_detection.run_model(
        model_name, prepared_tiny.df, prepared_tiny.feature_matrix,
        feature_columns=prepared_tiny.feature_columns,
    )
    assert len(result.df) == len(prepared_tiny.df)
    assert {"is_anomaly", "anomaly_score", "risk_level"}.issubset(result.df.columns)
    assert result.df["anomaly_score"].between(0.0, 1.0).all()
    assert result.anomaly_count >= 0


def test_scores_are_normalized(prepared_tiny):
    result = anomaly_detection.detect_isolation_forest(
        prepared_tiny.df, prepared_tiny.feature_matrix, contamination=0.05,
    )
    scores = result.df["anomaly_score"]
    assert scores.min() >= 0.0
    assert scores.max() <= 1.0


def test_risk_levels_match_thresholds(prepared_tiny):
    result = anomaly_detection.detect_isolation_forest(
        prepared_tiny.df, prepared_tiny.feature_matrix, contamination=0.05,
    )
    high = result.df[result.df["risk_level"] == "High"]["anomaly_score"]
    if not high.empty:
        assert high.min() >= 0.75


def test_unknown_model_raises(prepared_tiny):
    with pytest.raises(ValueError):
        anomaly_detection.run_model(
            "Nonexistent", prepared_tiny.df, prepared_tiny.feature_matrix,
        )


def test_ensemble_combines_members(prepared_tiny):
    result = anomaly_detection.detect_ensemble(
        prepared_tiny.df, prepared_tiny.feature_matrix, contamination=0.05,
        feature_columns=prepared_tiny.feature_columns,
    )
    assert result.model_name == "Ensemble"
    assert "members" in (result.train_meta or {})
    assert len(result.train_meta["members"]) == 5
