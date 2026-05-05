from src import synthetic_data_generator


def test_generate_dataset_shape():
    df = synthetic_data_generator.generate_dataset(
        n_flights=3, samples_per_flight=120, anomaly_ratio=0.0, seed=1,
    )
    assert len(df) == 3 * 120
    assert df["flight_id"].nunique() == 3
    assert {"timestamp", "altitude", "anomaly_label"}.issubset(df.columns)


def test_zero_anomaly_ratio_means_no_labels():
    df = synthetic_data_generator.generate_dataset(
        n_flights=1, samples_per_flight=100, anomaly_ratio=0.0, seed=1,
    )
    assert df["anomaly_label"].sum() == 0


def test_anomalies_are_injected():
    df = synthetic_data_generator.generate_dataset(
        n_flights=2, samples_per_flight=300, anomaly_ratio=0.1, seed=1,
    )
    assert df["anomaly_label"].sum() > 0


def test_seed_is_deterministic():
    a = synthetic_data_generator.generate_dataset(
        n_flights=2, samples_per_flight=100, anomaly_ratio=0.05, seed=99,
    )
    b = synthetic_data_generator.generate_dataset(
        n_flights=2, samples_per_flight=100, anomaly_ratio=0.05, seed=99,
    )
    assert (a["altitude"].to_numpy() == b["altitude"].to_numpy()).all()
