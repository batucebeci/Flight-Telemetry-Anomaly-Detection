"""Celery + Redis background tasks (sync fallback when unavailable)."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

from .logger import get_logger
from .optional_deps import has


log = get_logger(__name__)


BROKER_URL = os.getenv("FTAD_CELERY_BROKER", "redis://localhost:6379/0")
RESULT_BACKEND = os.getenv("FTAD_CELERY_RESULT", "redis://localhost:6379/1")


if has("celery"):
    from celery import Celery  # type: ignore[import-not-found]

    app = Celery("ftad", broker=BROKER_URL, backend=RESULT_BACKEND)
    app.conf.task_serializer = "json"
    app.conf.result_serializer = "json"
    app.conf.accept_content = ["json"]
    _celery_enabled = True
else:
    app = None
    _celery_enabled = False
    log.info("Celery not installed — tasks will run synchronously")


def _train_all_impl(csv_path: str) -> dict[str, Any]:
    from . import anomaly_detection, data_loader, model_comparison, preprocessing
    df = data_loader.load_any(csv_path)
    prepared = preprocessing.prepare(df)
    results = []
    for name in anomaly_detection.SUPPORTED_MODELS:
        if name in ("LSTM Autoencoder", "Transformer"):
            continue
        res = anomaly_detection.run_model(
            name, prepared.df, prepared.feature_matrix,
            feature_columns=prepared.feature_columns,
        )
        results.append(res)
    y = df["anomaly_label"] if "anomaly_label" in df.columns else None
    table = model_comparison.compare(results, y_true=y)
    return {"models": len(results), "summary": table.to_dict(orient="records")}


def _tune_impl(csv_path: str) -> dict[str, Any]:
    from . import data_loader, hyperparameter_tuning, preprocessing
    df = data_loader.load_any(csv_path)
    if "anomaly_label" not in df.columns:
        return {"error": "anomaly_label required for tuning"}
    prepared = preprocessing.prepare(df)
    results = hyperparameter_tuning.tune_all(
        prepared.df, prepared.feature_matrix,
        df["anomaly_label"].to_numpy(),
    )
    return {
        name: {"best_f1": r.best_f1, "params": r.best_params}
        for name, r in results.items()
    }


if _celery_enabled:
    train_all_models = app.task(name="ftad.train_all_models")(_train_all_impl)
    tune_models = app.task(name="ftad.tune_models")(_tune_impl)

    def submit_train_all(csv_path: str):
        return train_all_models.delay(csv_path)

    def submit_tune(csv_path: str):
        return tune_models.delay(csv_path)
else:
    def submit_train_all(csv_path: str):
        return _SyncResult(_train_all_impl(csv_path))

    def submit_tune(csv_path: str):
        return _SyncResult(_tune_impl(csv_path))


class _SyncResult:
    """AsyncResult-compatible stub for when Celery is missing."""
    def __init__(self, value):
        self._value = value
    def get(self, timeout=None):
        return self._value
    @property
    def ready(self):
        return True
    def successful(self):
        return True
