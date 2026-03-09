"""PostgreSQL / TimescaleDB integration."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import pandas as pd

from .logger import get_logger
from .optional_deps import require


log = get_logger(__name__)


DEFAULT_URL = os.getenv("FTAD_DATABASE_URL",
                       "postgresql+psycopg2://ftad:ftad@localhost:5432/ftad")


@dataclass
class DatabaseClient:
    """Lazy-init SQLAlchemy wrapper. Constructed via ``connect`` factory."""
    url: str
    _engine: object | None = None

    def engine(self):
        if self._engine is None:
            sa = require("sqlalchemy")
            self._engine = sa.create_engine(self.url, pool_pre_ping=True)
            log.info("Connected to %s", self.url.split("@")[-1])
        return self._engine

    @contextmanager
    def connect(self) -> Iterator[object]:
        eng = self.engine()
        with eng.begin() as conn:
            yield conn

    def init_schema(self) -> None:
        sa = require("sqlalchemy")
        with self.connect() as conn:
            conn.execute(sa.text("""
                CREATE TABLE IF NOT EXISTS telemetry (
                    tenant_id TEXT NOT NULL DEFAULT 'default',
                    flight_id TEXT NOT NULL,
                    timestamp TIMESTAMPTZ NOT NULL,
                    altitude DOUBLE PRECISION,
                    speed DOUBLE PRECISION,
                    battery_level DOUBLE PRECISION,
                    motor_temperature DOUBLE PRECISION,
                    latitude DOUBLE PRECISION,
                    longitude DOUBLE PRECISION,
                    signal_strength DOUBLE PRECISION,
                    gps_satellite_count DOUBLE PRECISION,
                    wind_speed DOUBLE PRECISION,
                    anomaly_label SMALLINT,
                    PRIMARY KEY (tenant_id, flight_id, timestamp)
                );
            """))
            try:
                conn.execute(sa.text("CREATE EXTENSION IF NOT EXISTS timescaledb;"))
                conn.execute(sa.text("""
                    SELECT create_hypertable('telemetry', 'timestamp',
                        if_not_exists => TRUE, migrate_data => TRUE);
                """))
                log.info("TimescaleDB hypertable ready")
            except Exception as exc:
                log.info("TimescaleDB unavailable, using plain Postgres: %s", exc)

            conn.execute(sa.text("""
                CREATE TABLE IF NOT EXISTS anomaly_results (
                    tenant_id TEXT NOT NULL DEFAULT 'default',
                    flight_id TEXT NOT NULL,
                    timestamp TIMESTAMPTZ NOT NULL,
                    model_name TEXT NOT NULL,
                    anomaly_score DOUBLE PRECISION,
                    is_anomaly SMALLINT,
                    risk_level TEXT,
                    PRIMARY KEY (tenant_id, flight_id, timestamp, model_name)
                );
            """))
            conn.execute(sa.text("""
                CREATE TABLE IF NOT EXISTS model_registry (
                    id SERIAL PRIMARY KEY,
                    tenant_id TEXT NOT NULL DEFAULT 'default',
                    name TEXT NOT NULL,
                    model_kind TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    metrics JSONB,
                    saved_at TIMESTAMPTZ DEFAULT NOW()
                );
            """))

    def write_telemetry(self, df: pd.DataFrame, tenant_id: str = "default") -> int:
        sa = require("sqlalchemy")
        frame = df.copy()
        frame["tenant_id"] = tenant_id
        with self.connect() as conn:
            frame.to_sql("telemetry", conn, if_exists="append", index=False, method="multi")
        log.info("Wrote %d telemetry rows for tenant %s", len(frame), tenant_id)
        return len(frame)

    def write_anomaly_results(self, df: pd.DataFrame, tenant_id: str = "default") -> int:
        frame = df[["flight_id", "timestamp", "model_name",
                    "anomaly_score", "is_anomaly", "risk_level"]].copy()
        frame["tenant_id"] = tenant_id
        with self.connect() as conn:
            frame.to_sql("anomaly_results", conn, if_exists="append", index=False, method="multi")
        return len(frame)

    def fetch_telemetry(
        self, tenant_id: str = "default", flight_id: str | None = None,
        limit: int = 100_000,
    ) -> pd.DataFrame:
        sa = require("sqlalchemy")
        query = "SELECT * FROM telemetry WHERE tenant_id = :tenant"
        params = {"tenant": tenant_id, "limit": limit}
        if flight_id:
            query += " AND flight_id = :fid"
            params["fid"] = flight_id
        query += " ORDER BY timestamp LIMIT :limit"
        with self.connect() as conn:
            return pd.read_sql(sa.text(query), conn, params=params)


def connect(url: str | None = None) -> DatabaseClient:
    return DatabaseClient(url=url or DEFAULT_URL)
