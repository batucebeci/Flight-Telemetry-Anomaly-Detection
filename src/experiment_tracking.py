"""Experiment tracking via MLflow (JSONL fallback)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import CONFIG, ensure_runtime_dirs
from .logger import get_logger
from .optional_deps import has


log = get_logger(__name__)


@dataclass
class RunRecord:
    model_name: str
    params: dict
    metrics: dict
    tags: dict = field(default_factory=dict)
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


def _jsonl_path() -> Path:
    ensure_runtime_dirs()
    return CONFIG.paths.reports_dir / "runs.jsonl"


def log_run(
    record: RunRecord,
    estimator: Any | None = None,
    experiment_name: str = "flight-telemetry-anomaly",
) -> str:
    """Log an experiment run. Returns the run id (mlflow id or local UUID)."""
    if has("mlflow"):
        import mlflow  # type: ignore[import-not-found]
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run() as run:
            mlflow.log_params(record.params)
            mlflow.log_metrics(record.metrics)
            for k, v in record.tags.items():
                mlflow.set_tag(k, v)
            mlflow.set_tag("model_name", record.model_name)
            if estimator is not None:
                try:
                    mlflow.sklearn.log_model(estimator, artifact_path="model")
                except Exception as exc:
                    log.warning("Could not log estimator: %s", exc)
            log.info("Logged run %s to MLflow", run.info.run_id)
            return run.info.run_id

    path = _jsonl_path()
    line = json.dumps(asdict(record), default=str)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    log.info("MLflow unavailable — wrote run to %s", path)
    return record.started_at


def list_local_runs() -> list[dict]:
    path = _jsonl_path()
    if not path.exists():
        return []
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return out
