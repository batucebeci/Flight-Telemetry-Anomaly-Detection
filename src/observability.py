"""Prometheus metrics + Sentry error tracking."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager

from .logger import get_logger
from .optional_deps import has


log = get_logger(__name__)


class _NoOpMetric:
    def labels(self, *_args, **_kwargs): return self
    def inc(self, *_args, **_kwargs): pass
    def observe(self, *_args, **_kwargs): pass
    def set(self, *_args, **_kwargs): pass


if has("prometheus_client"):
    from prometheus_client import Counter, Histogram, Gauge, start_http_server  # type: ignore[import-not-found]

    DETECTION_TOTAL = Counter(
        "ftad_detection_total", "Total anomaly detection runs",
        ["model", "tenant"],
    )
    DETECTION_LATENCY = Histogram(
        "ftad_detection_latency_seconds", "Detection latency in seconds",
        ["model"],
    )
    ANOMALIES_FOUND = Counter(
        "ftad_anomalies_total", "Number of anomalies surfaced",
        ["model", "tenant", "risk_level"],
    )
    ACTIVE_STREAMS = Gauge(
        "ftad_active_streams", "Number of active streaming sources",
    )
    _prometheus_enabled = True
else:
    DETECTION_TOTAL = _NoOpMetric()
    DETECTION_LATENCY = _NoOpMetric()
    ANOMALIES_FOUND = _NoOpMetric()
    ACTIVE_STREAMS = _NoOpMetric()
    _prometheus_enabled = False


_sentry_initialized = False


def init_sentry() -> bool:
    global _sentry_initialized
    if _sentry_initialized:
        return True
    dsn = os.getenv("FTAD_SENTRY_DSN")
    if not dsn or not has("sentry_sdk"):
        return False
    import sentry_sdk  # type: ignore[import-not-found]
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=float(os.getenv("FTAD_SENTRY_TRACES", "0.1")),
        environment=os.getenv("FTAD_ENV", "development"),
    )
    _sentry_initialized = True
    log.info("Sentry error tracking initialized")
    return True


def start_metrics_server(port: int = 9090) -> None:
    if _prometheus_enabled:
        start_http_server(port)
        log.info("Prometheus metrics server on :%d", port)


@contextmanager
def time_detection(model_name: str, tenant_id: str = "default"):
    start = time.perf_counter()
    try:
        yield
    finally:
        DETECTION_LATENCY.labels(model=model_name).observe(time.perf_counter() - start)
        DETECTION_TOTAL.labels(model=model_name, tenant=tenant_id).inc()


def record_detection(result, tenant_id: str = "default") -> None:
    if result is None or not _prometheus_enabled:
        return
    if "risk_level" not in result.df.columns:
        return
    for level, n in result.df["risk_level"].value_counts().to_dict().items():
        ANOMALIES_FOUND.labels(
            model=result.model_name, tenant=tenant_id, risk_level=level,
        ).inc(int(n))
