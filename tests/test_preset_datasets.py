import pytest

from src import preset_datasets


@pytest.mark.parametrize("preset_id", [m.id for m in preset_datasets.list_presets()])
def test_each_preset_loads(preset_id):
    df = preset_datasets.load_preset(preset_id)
    assert not df.empty
    assert {"timestamp", "flight_id", "anomaly_label"}.issubset(df.columns)
    assert df["timestamp"].is_monotonic_increasing or df["flight_id"].nunique() > 1


def test_unknown_preset_raises():
    with pytest.raises(KeyError):
        preset_datasets.load_preset("does_not_exist")


def test_clean_cruise_has_no_anomalies():
    df = preset_datasets.load_preset("clean_cruise")
    assert df["anomaly_label"].sum() == 0


def test_motor_failure_has_anomalies():
    df = preset_datasets.load_preset("motor_failure")
    assert df["anomaly_label"].sum() > 0
    assert (df["motor_temperature"].max() > 70)


def test_swarm_operation_has_12_flights():
    df = preset_datasets.load_preset("swarm_operation")
    assert df["flight_id"].nunique() == 12


def test_summary_table_lists_all_presets():
    table = preset_datasets.preset_summary_table()
    assert len(table) == len(preset_datasets.list_presets())
    assert {"id", "name", "difficulty", "flights"}.issubset(table.columns)


def test_materialize_writes_files(tmp_path):
    paths = preset_datasets.materialize_all(directory=str(tmp_path))
    assert len(paths) == len(preset_datasets.list_presets())
    for p in paths:
        from pathlib import Path
        assert Path(p).exists() and Path(p).stat().st_size > 0


def test_gps_jamming_drops_satellites():
    df = preset_datasets.load_preset("gps_jamming")
    assert (df["gps_satellite_count"] < 5).any()


def test_long_endurance_has_drift():
    df = preset_datasets.load_preset("long_endurance")
    early_temp = df["motor_temperature"].iloc[:100].mean()
    late_temp = df["motor_temperature"].iloc[-100:].mean()
    assert late_temp > early_temp + 5
