"""Centralized application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class PathsConfig:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    models_dir: Path = PROJECT_ROOT / "models"
    logs_dir: Path = PROJECT_ROOT / "logs"

    @property
    def processed_dir(self) -> Path:
        return self.outputs_dir / "processed"

    @property
    def anomalies_dir(self) -> Path:
        return self.outputs_dir / "anomalies"

    @property
    def reports_dir(self) -> Path:
        return self.outputs_dir / "reports"


@dataclass(frozen=True)
class FeatureConfig:
    rolling_windows: tuple[int, ...] = (5, 10, 30)
    fft_window: int = 64
    fft_top_k: int = 3
    include_haversine: bool = True
    include_interactions: bool = True
    include_fft: bool = True


@dataclass(frozen=True)
class ModelConfig:
    contamination: float = _env_float("FTAD_CONTAMINATION", 0.03)
    iforest_estimators: int = 200
    ocsvm_subsample: int = 5000
    lof_neighbors: int = 35
    dbscan_eps: float = 2.5
    dbscan_min_samples: int = 5
    autoencoder_hidden: tuple[int, ...] = (32, 16, 8, 16, 32)
    autoencoder_epochs: int = 30
    autoencoder_batch: int = 128
    autoencoder_lr: float = 2e-3
    random_state: int = 42


@dataclass(frozen=True)
class RiskConfig:
    high_threshold: float = 0.75
    medium_threshold: float = 0.5


@dataclass(frozen=True)
class AppConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    log_level: str = os.getenv("FTAD_LOG_LEVEL", "INFO")


CONFIG = AppConfig()


def ensure_runtime_dirs() -> None:
    """Create runtime directories on first use."""
    p = CONFIG.paths
    for path in (p.outputs_dir, p.models_dir, p.logs_dir,
                 p.processed_dir, p.anomalies_dir, p.reports_dir):
        path.mkdir(parents=True, exist_ok=True)
