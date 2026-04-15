from io import StringIO

import pandas as pd
import pytest

from src import data_loader


def test_summarize_basic(small_dataset):
    summary = data_loader.summarize(small_dataset)
    assert summary.n_rows == len(small_dataset)
    assert summary.n_flights == 2
    assert summary.has_anomaly_label is True
    assert "altitude" in summary.sensor_columns


def test_load_csv_round_trip(small_dataset):
    buf = StringIO()
    small_dataset.to_csv(buf, index=False)
    buf.seek(0)
    loaded = data_loader.load_csv(buf)
    assert len(loaded) == len(small_dataset)
    assert pd.api.types.is_datetime64_any_dtype(loaded["timestamp"])


def test_missing_required_column_raises():
    df = pd.DataFrame({"timestamp": ["2026-01-01"]})
    buf = StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    with pytest.raises(data_loader.DataValidationError):
        data_loader.load_csv(buf)


def test_empty_csv_raises():
    buf = StringIO("timestamp,flight_id\n")
    with pytest.raises(data_loader.DataValidationError):
        data_loader.load_csv(buf)
