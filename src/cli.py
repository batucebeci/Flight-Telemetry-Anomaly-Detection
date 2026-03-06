"""Command-line interface (Typer with argparse fallback)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from .config import ensure_runtime_dirs
from .logger import get_logger
from .optional_deps import has, require


log = get_logger(__name__)


def _cmd_generate(flights: int, samples: int, anomaly_ratio: float, out: Path):
    from . import synthetic_data_generator
    df = synthetic_data_generator.generate_dataset(
        n_flights=flights, samples_per_flight=samples, anomaly_ratio=anomaly_ratio, seed=42,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows → {out}")


def _cmd_detect(csv: Path, model: str, contamination: float):
    from . import anomaly_detection, data_loader, preprocessing
    df = data_loader.load_any(csv)
    prepared = preprocessing.prepare(df)
    kwargs = {"contamination": contamination} if model not in ("DBSCAN", "Ensemble") else {}
    if model == "Ensemble":
        kwargs["contamination"] = contamination
    if model == "One-Class SVM":
        kwargs = {"nu": contamination}
    result = anomaly_detection.run_model(
        model, prepared.df, prepared.feature_matrix,
        feature_columns=prepared.feature_columns, **kwargs,
    )
    print(f"{result.model_name}: {result.anomaly_count} anomalies ({result.anomaly_ratio:.2%})")


def _cmd_tune(csv: Path):
    from . import data_loader, hyperparameter_tuning, preprocessing
    df = data_loader.load_any(csv)
    if "anomaly_label" not in df.columns:
        print("anomaly_label column required for tuning", file=sys.stderr)
        sys.exit(2)
    prepared = preprocessing.prepare(df)
    results = hyperparameter_tuning.tune_all(
        prepared.df, prepared.feature_matrix, df["anomaly_label"].to_numpy(),
    )
    summary = {name: {"best_f1": r.best_f1, "params": r.best_params}
               for name, r in results.items()}
    print(json.dumps(summary, indent=2))


def _cmd_serve(host: str, port: int):
    if not has("fastapi"):
        print("fastapi not installed. pip install fastapi uvicorn", file=sys.stderr)
        sys.exit(1)
    uvicorn = require("uvicorn")
    uvicorn.run("src.api:app", host=host, port=port, reload=False)


def _cmd_stream_mqtt(host: str, port: int, topic: str, max_messages: int):
    from .streaming_sources import MQTTStreamSource, consume_to_callback, StreamMessage
    def _on(msg: StreamMessage):
        print(json.dumps({"topic": msg.topic, "payload": msg.payload}))
    consume_to_callback(MQTTStreamSource(host=host, port=port, topic=topic),
                        callback=_on, max_messages=max_messages)


def _cmd_create_user(username: str, password: str, tenant_id: str, role: str):
    from . import auth
    user = auth.create_user(username, password, tenant_id=tenant_id, roles=[role])
    print(f"Created user {user.username} (tenant={user.tenant_id}, roles={user.roles})")


def _build_typer_app():
    typer = require("typer")
    app = typer.Typer(help="Flight Telemetry Anomaly Detection CLI")

    @app.command()
    def generate(flights: int = 5, samples: int = 600, anomaly_ratio: float = 0.03,
                 out: Path = Path("data/generated.csv")):
        _cmd_generate(flights, samples, anomaly_ratio, out)

    @app.command()
    def detect(csv: Path, model: str = "Isolation Forest", contamination: float = 0.03):
        _cmd_detect(csv, model, contamination)

    @app.command()
    def tune(csv: Path):
        _cmd_tune(csv)

    @app.command()
    def serve(host: str = "0.0.0.0", port: int = 8000):
        _cmd_serve(host, port)

    @app.command("stream-mqtt")
    def stream_mqtt(host: str = "localhost", port: int = 1883,
                    topic: str = "telemetry/#", max_messages: int = 100):
        _cmd_stream_mqtt(host, port, topic, max_messages)

    @app.command("create-user")
    def create_user(username: str, password: str,
                    tenant_id: str = "default", role: str = "viewer"):
        _cmd_create_user(username, password, tenant_id, role)

    return app


def _argparse_fallback():
    import argparse
    parser = argparse.ArgumentParser(prog="ftad")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--flights", type=int, default=5)
    g.add_argument("--samples", type=int, default=600)
    g.add_argument("--anomaly-ratio", type=float, default=0.03)
    g.add_argument("--out", type=Path, default=Path("data/generated.csv"))

    d = sub.add_parser("detect")
    d.add_argument("--csv", type=Path, required=True)
    d.add_argument("--model", default="Isolation Forest")
    d.add_argument("--contamination", type=float, default=0.03)

    t = sub.add_parser("tune")
    t.add_argument("--csv", type=Path, required=True)

    s = sub.add_parser("serve")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)

    sm = sub.add_parser("stream-mqtt")
    sm.add_argument("--host", default="localhost")
    sm.add_argument("--port", type=int, default=1883)
    sm.add_argument("--topic", default="telemetry/#")
    sm.add_argument("--max-messages", type=int, default=100)

    u = sub.add_parser("create-user")
    u.add_argument("username")
    u.add_argument("password")
    u.add_argument("--tenant-id", default="default")
    u.add_argument("--role", default="viewer")

    args = parser.parse_args()
    ensure_runtime_dirs()
    if args.cmd == "generate":
        _cmd_generate(args.flights, args.samples, args.anomaly_ratio, args.out)
    elif args.cmd == "detect":
        _cmd_detect(args.csv, args.model, args.contamination)
    elif args.cmd == "tune":
        _cmd_tune(args.csv)
    elif args.cmd == "serve":
        _cmd_serve(args.host, args.port)
    elif args.cmd == "stream-mqtt":
        _cmd_stream_mqtt(args.host, args.port, args.topic, args.max_messages)
    elif args.cmd == "create-user":
        _cmd_create_user(args.username, args.password, args.tenant_id, args.role)


def main() -> None:
    ensure_runtime_dirs()
    if has("typer"):
        _build_typer_app()()
    else:
        _argparse_fallback()


if __name__ == "__main__":
    main()
