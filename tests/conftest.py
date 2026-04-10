"""Shared fixtures for the test suite."""

from __future__ import annotations

import pytest

from src import preprocessing, synthetic_data_generator


@pytest.fixture(scope="session")
def small_dataset():
    """Two flights, 200 samples each, 5% anomalies, deterministic."""
    return synthetic_data_generator.generate_dataset(
        n_flights=2,
        samples_per_flight=200,
        anomaly_ratio=0.05,
        seed=42,
    )


@pytest.fixture(scope="session")
def tiny_dataset():
    """Single flight, 80 samples — minimal but valid for fast tests."""
    return synthetic_data_generator.generate_dataset(
        n_flights=1,
        samples_per_flight=80,
        anomaly_ratio=0.05,
        seed=7,
    )


@pytest.fixture(scope="session")
def prepared_small(small_dataset):
    return preprocessing.prepare(small_dataset)


@pytest.fixture(scope="session")
def prepared_tiny(tiny_dataset):
    return preprocessing.prepare(tiny_dataset)
