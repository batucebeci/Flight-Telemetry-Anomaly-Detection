"""Operator feedback / active-learning label store."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from .tenancy import tenant_paths


VERDICTS = ("true_positive", "false_positive", "missed", "unknown")


@dataclass
class FeedbackEntry:
    tenant_id: str
    flight_id: str
    timestamp: str
    model_name: str
    verdict: str
    notes: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


def _path(tenant_id: str) -> Path:
    return tenant_paths(tenant_id).reports_dir / "feedback.jsonl"


def record(entry: FeedbackEntry) -> Path:
    if entry.verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}")
    path = _path(entry.tenant_id)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(entry)) + "\n")
    return path


def load_all(tenant_id: str = "default") -> pd.DataFrame:
    path = _path(tenant_id)
    if not path.exists():
        return pd.DataFrame(columns=["tenant_id", "flight_id", "timestamp",
                                     "model_name", "verdict", "notes", "created_at"])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def label_summary(tenant_id: str = "default") -> pd.DataFrame:
    df = load_all(tenant_id)
    if df.empty:
        return pd.DataFrame(columns=["verdict", "count"])
    return df["verdict"].value_counts().reset_index(names=["verdict", "count"])
