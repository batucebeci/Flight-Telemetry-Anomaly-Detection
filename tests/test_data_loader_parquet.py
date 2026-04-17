from src import data_loader


def test_parquet_round_trip(tmp_path, small_dataset):
    path = tmp_path / "telemetry.parquet"
    data_loader.to_parquet(small_dataset, path)
    loaded = data_loader.load_parquet(path)
    assert len(loaded) == len(small_dataset)
    assert "altitude" in loaded.columns


def test_load_any_dispatch(tmp_path, small_dataset):
    parquet = tmp_path / "t.parquet"
    csv = tmp_path / "t.csv"
    data_loader.to_parquet(small_dataset, parquet)
    small_dataset.to_csv(csv, index=False)
    assert len(data_loader.load_any(parquet)) == len(small_dataset)
    assert len(data_loader.load_any(csv)) == len(small_dataset)
