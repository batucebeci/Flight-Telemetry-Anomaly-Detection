import pandas as pd

from src import live_monitoring


def test_baseline_then_stream(prepared_small):
    state = live_monitoring.fit_baseline(
        prepared_small.df, prepared_small.feature_columns, warmup_ratio=0.3,
    )
    chunks = list(live_monitoring.iter_chunks(prepared_small.df, chunk_size=50))
    assert len(chunks) > 1

    for chunk in chunks:
        scored = live_monitoring.score_chunk(state, chunk)
        assert {"is_anomaly", "anomaly_score", "risk_level"}.issubset(scored.columns)
        assert scored["anomaly_score"].between(0.0, 1.0).all()

    assert len(state.processed) == len(prepared_small.df)


def test_empty_chunk_returns_empty(prepared_small):
    state = live_monitoring.fit_baseline(
        prepared_small.df, prepared_small.feature_columns, warmup_ratio=0.3,
    )
    out = live_monitoring.score_chunk(state, prepared_small.df.iloc[0:0])
    assert out.empty
