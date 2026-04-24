from src import flight_phase


def test_detect_phases_runs(small_dataset):
    tagged = flight_phase.detect_phases(small_dataset)
    assert "flight_phase" in tagged.columns
    assert set(tagged["flight_phase"]).issubset(set(flight_phase.PHASES))


def test_phase_summary(small_dataset):
    tagged = flight_phase.detect_phases(small_dataset)
    summary = flight_phase.phase_summary(tagged)
    assert "phase" in summary.columns
    assert summary["rows"].sum() == len(small_dataset)
