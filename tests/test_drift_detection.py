import numpy as np
import pandas as pd

from src import drift_detection


def test_ks_test_detects_shift():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 500)})
    cur = pd.DataFrame({"x": rng.normal(3, 1, 500)})
    out = drift_detection.ks_test_per_feature(ref, cur)
    assert not out.empty
    assert bool(out.iloc[0]["drift_detected"])


def test_psi_zero_for_identical_distribution():
    rng = np.random.default_rng(0)
    data = rng.normal(0, 1, 500)
    assert drift_detection.population_stability_index(data, data) < 0.1


def test_psi_high_for_shifted_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 1000)
    cur = rng.normal(2, 1, 1000)
    psi = drift_detection.population_stability_index(ref, cur)
    assert psi > 0.25


def test_page_hinkley_triggers_on_step_change():
    series = np.concatenate([np.zeros(200), np.full(200, 10.0)])
    out = drift_detection.page_hinkley_run(series, threshold=20.0)
    assert out["drift"].any()
