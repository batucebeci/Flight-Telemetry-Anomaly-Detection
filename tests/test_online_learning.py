import numpy as np

from src import online_learning


def test_incremental_detector_runs():
    det = online_learning.IncrementalMeanShiftDetector(threshold=2.0)
    rng = np.random.default_rng(0)
    flagged = 0
    for v in rng.normal(0, 1, 500):
        result = det.update(np.array([v]))
        flagged += result.is_anomaly
    assert 0 <= flagged < 500


def test_incremental_detector_flags_outliers():
    det = online_learning.IncrementalMeanShiftDetector(threshold=2.0)
    for _ in range(100):
        det.update(np.array([0.0, 0.1, -0.05]))
    out = det.update(np.array([100.0, 100.0, 100.0]))
    assert out.is_anomaly == 1


def test_make_detector_fallback_works():
    det = online_learning.make_detector(kind="auto")
    assert det is not None
