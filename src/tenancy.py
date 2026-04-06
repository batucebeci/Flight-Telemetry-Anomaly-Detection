"""Multi-tenant scoping helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import CONFIG


DEFAULT_TENANT = "default"


@dataclass
class TenantPaths:
    tenant_id: str
    models_dir: Path
    outputs_dir: Path
    reports_dir: Path
    processed_dir: Path
    anomalies_dir: Path

    def ensure(self) -> None:
        for p in (self.models_dir, self.outputs_dir, self.reports_dir,
                  self.processed_dir, self.anomalies_dir):
            p.mkdir(parents=True, exist_ok=True)


def tenant_paths(tenant_id: str = DEFAULT_TENANT) -> TenantPaths:
    base_models = CONFIG.paths.models_dir / tenant_id
    base_outputs = CONFIG.paths.outputs_dir / tenant_id
    tp = TenantPaths(
        tenant_id=tenant_id,
        models_dir=base_models,
        outputs_dir=base_outputs,
        reports_dir=base_outputs / "reports",
        processed_dir=base_outputs / "processed",
        anomalies_dir=base_outputs / "anomalies",
    )
    tp.ensure()
    return tp


def scope_dataframe(df: pd.DataFrame, tenant_id: str) -> pd.DataFrame:
    """Add a tenant_id column if missing, or filter to the given tenant."""
    if "tenant_id" not in df.columns:
        df = df.copy()
        df["tenant_id"] = tenant_id
        return df
    return df[df["tenant_id"] == tenant_id].reset_index(drop=True)
