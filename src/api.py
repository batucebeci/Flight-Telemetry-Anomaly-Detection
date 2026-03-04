"""FastAPI REST + WebSocket server."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import numpy as np
import pandas as pd

from . import (
    anomaly_detection,
    auth,
    model_persistence,
    preprocessing,
    tasks,
    tenancy,
)
from .logger import get_logger
from .notifications import Alert, NotificationDispatcher
from .optional_deps import has, require


log = get_logger(__name__)


if has("fastapi"):
    fastapi = require("fastapi")
    FastAPI = fastapi.FastAPI
    Depends = fastapi.Depends
    HTTPException = fastapi.HTTPException
    WebSocket = fastapi.WebSocket
    WebSocketDisconnect = fastapi.WebSocketDisconnect
    security = fastapi.security
    APIKeyHeader = security.APIKeyHeader
else:
    FastAPI = None  # type: ignore

app = None


def create_app():
    """Construct the FastAPI app. Returns None if fastapi is not installed."""
    if FastAPI is None:
        log.warning("fastapi not installed — API disabled")
        return None

    auth.ensure_default_admin()

    api = FastAPI(
        title="Flight Telemetry Anomaly Detection API",
        version="0.3.0",
        description="REST + WebSocket interface for the FTAD platform.",
    )

    bearer = APIKeyHeader(name="Authorization", auto_error=False)

    def _current_user(token: str | None = Depends(bearer)) -> auth.CurrentUser:
        if not token:
            raise HTTPException(status_code=401, detail="Missing bearer token")
        if token.lower().startswith("bearer "):
            token = token[7:]
        user = auth.verify_token(token)
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid or expired token")
        return user

    @api.post("/auth/token")
    def token(payload: dict[str, Any]):
        username = payload.get("username", "")
        password = payload.get("password", "")
        user = auth.verify_credentials(username, password)
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid credentials")
        return {"access_token": auth.issue_token(user), "token_type": "bearer"}

    @api.get("/models")
    def list_models(user: auth.CurrentUser = Depends(_current_user)):
        paths = tenancy.tenant_paths(user.tenant_id)
        bundles = model_persistence.list_bundles(directory=paths.models_dir)
        return {"models": [p.name for p in bundles]}

    @api.post("/predict")
    def predict(payload: dict[str, Any],
                user: auth.CurrentUser = Depends(_current_user)):
        bundle_name = payload.get("model")
        rows = payload.get("rows", [])
        if not bundle_name or not rows:
            raise HTTPException(status_code=400, detail="`model` and `rows` are required")
        paths = tenancy.tenant_paths(user.tenant_id)
        path = paths.models_dir / bundle_name
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Model {bundle_name} not found")
        bundle = model_persistence.load_bundle(path)

        df = pd.DataFrame(rows)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        prepared = preprocessing.prepare(df)
        matrix = np.zeros((len(df), len(bundle.feature_columns)))
        for i, col in enumerate(bundle.feature_columns):
            if col in prepared.df.columns:
                matrix[:, i] = prepared.df[col].to_numpy()
        scaled = bundle.scaler.transform(matrix)
        if hasattr(bundle.estimator, "predict"):
            preds = bundle.estimator.predict(scaled)
            scores = -bundle.estimator.score_samples(scaled) if hasattr(
                bundle.estimator, "score_samples") else preds.astype(float)
        else:
            raise HTTPException(status_code=400, detail="Estimator has no predict method")
        return {
            "predictions": preds.tolist(),
            "scores": scores.tolist(),
            "model": bundle.model_name,
        }

    @api.post("/train")
    def train(payload: dict[str, Any],
              user: auth.CurrentUser = Depends(_current_user)):
        if "admin" not in user.roles:
            raise HTTPException(status_code=403, detail="Admin role required")
        csv_path = payload.get("csv_path")
        if not csv_path:
            raise HTTPException(status_code=400, detail="`csv_path` is required")
        async_result = tasks.submit_train_all(csv_path)
        return {"task_id": getattr(async_result, "id", "sync"), "queued": True}

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.websocket("/stream")
    async def stream(ws: WebSocket):
        await ws.accept()
        dispatcher = NotificationDispatcher()
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await ws.send_json({"error": "invalid JSON"})
                    continue
                score = float(msg.get("score", 0.0))
                if score >= 0.85:
                    dispatcher.send(Alert(
                        severity="critical",
                        title="High-risk live score",
                        body=f"Score {score:.3f} on {msg.get('flight_id')}",
                        metadata=msg,
                    ))
                await ws.send_json({"received": True, "score": score})
                await asyncio.sleep(0)
        except WebSocketDisconnect:
            log.info("Client disconnected from /stream")

    return api


app = create_app()
