from src import anomaly_detection, explainability


def test_top_feature_contributors_returns_rows(prepared_small):
    result = anomaly_detection.detect_isolation_forest(
        prepared_small.df, prepared_small.feature_matrix, contamination=0.05,
    )
    contrib = explainability.top_feature_contributors(
        result.df, prepared_small.feature_columns, top_k=3,
    )
    if result.anomaly_count == 0:
        assert contrib.empty
    else:
        assert not contrib.empty
        assert (contrib["rank"] <= 3).all()
        assert set(contrib["feature"]).issubset(prepared_small.feature_columns)


def test_global_feature_importance_sorted(prepared_small):
    result = anomaly_detection.detect_isolation_forest(
        prepared_small.df, prepared_small.feature_matrix, contamination=0.05,
    )
    importance = explainability.global_feature_importance(
        result.df, prepared_small.feature_columns,
    )
    if not importance.empty:
        vals = importance["mean_abs_zscore"].to_numpy()
        assert (vals[:-1] >= vals[1:]).all()
