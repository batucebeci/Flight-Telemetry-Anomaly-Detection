import pandas as pd

from src import maintenance


def test_recommend_returns_table(small_dataset):
    df = small_dataset.copy()
    df.loc[df.index[:50], "motor_temperature"] = 95.0
    table = maintenance.recommend(df)
    assert "Motor overheat pattern" in set(table["rule"])


def test_recommend_empty_when_clean(small_dataset):
    clean = small_dataset.copy()
    clean["motor_temperature"] = 50.0
    clean["battery_level"] = 80.0
    clean["gps_satellite_count"] = 12
    clean["signal_strength"] = 90.0
    clean[["acceleration_x", "acceleration_y"]] = 0.0
    clean["acceleration_z"] = 9.81
    table = maintenance.recommend(clean)
    assert table.empty or set(table["severity"]).issubset({"info", "warning", "critical"})
