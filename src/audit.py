"""Append-only audit log."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import CONFIG, ensure_runtime_dirs


@dataclass
class AuditEvent:
    action: str
    actor: str
    tenant_id: str = "default"
    metadata: dict = field(default_factory=dict)
    at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


def _path() -> Path:
    ensure_runtime_dirs()
    return CONFIG.paths.logs_dir / "audit.jsonl"


def record(action: str, actor: str = "system", tenant_id: str = "default",
           **metadata) -> AuditEvent:
    event = AuditEvent(action=action, actor=actor, tenant_id=tenant_id, metadata=metadata)
    with _path().open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(event)) + "\n")
    return event


def load_all() -> pd.DataFrame:
    path = _path()
    if not path.exists():
        return pd.DataFrame(columns=["at", "actor", "tenant_id", "action", "metadata"])
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    df = pd.DataFrame(rows)
    if not df.empty:
        df["at"] = pd.to_datetime(df["at"])
        df = df.sort_values("at", ascending=False)
    return df.reset_index(drop=True)
