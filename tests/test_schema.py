import pandas as pd

from src import schema


def test_validate_clean_dataframe(small_dataset):
    report = schema.validate_dataframe(small_dataset)
    assert report.errors == []


def test_validate_missing_required():
    df = pd.DataFrame({"foo": [1, 2, 3]})
    report = schema.validate_dataframe(df)
    assert any("flight_id" in e or "timestamp" in e for e in report.errors)


def test_validate_warns_on_out_of_range(small_dataset):
    bad = small_dataset.copy()
    bad.loc[bad.index[0], "battery_level"] = 999
    report = schema.validate_dataframe(bad)
    assert any("battery_level" in w for w in report.warnings)
