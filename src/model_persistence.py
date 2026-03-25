"""Save and load fitted anomaly detection bundles."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib

from .config import CONFIG, ensure_runtime_dirs
from .logger import get_logger


log = get_logger(__name__)


@dataclass
class ModelBundle:
    model_name: str
    estimator: Any
    feature_columns: list[str]
    scaler: Any
    config_snapshot: dict
    saved_at: str


def _safe_filename(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_").lower()


def save_bundle(
    model_name: str,
    estimator: Any,
    feature_columns: list[str],
    scaler: Any,
    filename: str | None = None,
    directory: str | Path | None = None,
) -> Path:
    if estimator is None:
        raise ValueError(f"Cannot persist {model_name}: no fitted estimator available.")

    target_dir = Path(directory) if directory is not None else CONFIG.paths.models_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    bundle = ModelBundle(
        model_name=model_name,
        estimator=estimator,
        feature_columns=list(feature_columns),
        scaler=scaler,
        config_snapshot={
            "contamination": CONFIG.models.contamination,
            "iforest_estimators": CONFIG.models.iforest_estimators,
            "rolling_windows": list(CONFIG.features.rolling_windows),
        },
        saved_at=datetime.now().isoformat(timespec="seconds"),
    )
    safe = _safe_filename(filename or model_name)
    path = target_dir / f"{safe}.joblib"
    joblib.dump(bundle, path)
    log.info("Saved model bundle %s -> %s", model_name, path)
    return path


def load_bundle(path: str | Path) -> ModelBundle:
    path = Path(path)
    bundle = joblib.load(path)
    log.info("Loaded model bundle from %s", path)
    return bundle


def list_bundles(directory: str | Path | None = None) -> list[Path]:
    target_dir = Path(directory) if directory is not None else CONFIG.paths.models_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    return sorted(target_dir.glob("*.joblib"))


def delete_bundle(path: str | Path) -> None:
    path = Path(path)
    if path.exists():
        path.unlink()
        log.info("Deleted model bundle %s", path)
