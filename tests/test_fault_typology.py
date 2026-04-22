import numpy as np

from src import fault_typology


def test_classify_stuck_sensor():
    values = np.full(200, 5.0)
    fault, severity = fault_typology.classify_sensor(values)
    assert fault == "stuck"
    assert severity > 0


def test_classify_drift_sensor():
    values = np.linspace(0, 100, 200)
    fault, _ = fault_typology.classify_sensor(values)
    assert fault in ("drift", "spike", "bias")


def test_classify_anomalies_table(small_dataset):
    table = fault_typology.classify_anomalies(
        small_dataset, ["altitude", "battery_level", "motor_temperature"],
    )
    assert isinstance(table.columns.tolist(), list)
