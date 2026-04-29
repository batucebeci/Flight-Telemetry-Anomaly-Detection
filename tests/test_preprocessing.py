import numpy as np

from src import preprocessing


def test_prepare_has_feature_matrix(prepared_small):
    assert prepared_small.feature_matrix.ndim == 2
    assert prepared_small.feature_matrix.shape[0] == len(prepared_small.df)
    assert prepared_small.feature_matrix.shape[1] == len(prepared_small.feature_columns)


def test_prepare_no_nans(prepared_small):
    assert not np.isnan(prepared_small.feature_matrix).any()


def test_derived_columns_present(prepared_small):
    cols = set(prepared_small.df.columns)
    assert "speed_change" in cols
    assert "battery_drop_rate" in cols
    assert any(c.startswith("rolling_mean_motor_temperature_") for c in cols)


def test_haversine_speed_added(prepared_small):
    assert "gps_ground_speed" in prepared_small.df.columns


def test_feature_columns_exclude_labels(prepared_small):
    forbidden = {"anomaly_label", "is_anomaly", "anomaly_score", "flight_id", "timestamp"}
    assert not forbidden.intersection(prepared_small.feature_columns)


def test_acceleration_magnitude_positive(prepared_small):
    assert (prepared_small.df["acceleration_magnitude"] >= 0).all()
