"""Lazy optional imports with install hints."""

from __future__ import annotations

import importlib
from types import ModuleType


_INSTALL_HINTS = {
    "torch": "pip install torch --index-url https://download.pytorch.org/whl/cpu",
    "shap": "pip install shap",
    "mlflow": "pip install mlflow",
    "river": "pip install river",
    "paho.mqtt.client": "pip install paho-mqtt",
    "confluent_kafka": "pip install confluent-kafka",
    "kafka": "pip install kafka-python",
    "celery": "pip install celery redis",
    "fastapi": "pip install fastapi uvicorn",
    "folium": "pip install folium streamlit-folium",
    "reportlab": "pip install reportlab",
    "sqlalchemy": "pip install sqlalchemy psycopg2-binary",
    "psycopg2": "pip install psycopg2-binary",
    "sentry_sdk": "pip install sentry-sdk",
    "prometheus_client": "pip install prometheus-client",
    "boruta": "pip install boruta",
    "pydantic": "pip install pydantic",
    "typer": "pip install typer[all]",
}


def has(name: str) -> bool:
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


def require(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        hint = _INSTALL_HINTS.get(name, f"pip install {name}")
        raise ImportError(
            f"Optional dependency '{name}' is not installed. Install it with: {hint}"
        ) from exc
