# Flight Telemetry Anomaly Detection

Streamlit dashboard for detecting anomalies in drone / UAV telemetry. Eight
detectors (classical + deep learning), SHAP explainability, concept drift,
hyperparameter tuning, live streaming, multi-tenant auth, FastAPI REST,
ten curated preset scenarios.

## Quickstart

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501 and pick a preset from the **Curated presets** tab.

## Docker

```powershell
docker compose up --build
```

## Tests

```powershell
pip install -r requirements-dev.txt
pytest -q
python scripts/smoke_test.py
```

## CLI

```powershell
python -m src.cli generate --flights 5 --out data/synth.csv
python -m src.cli detect   --csv data/synth.csv --model "Isolation Forest"
python -m src.cli tune     --csv data/synth.csv
python -m src.cli serve    --port 8000
```

## Optional features

Install on demand:

| Capability | Install |
|---|---|
| PyTorch LSTM / Transformer | `pip install torch` |
| True SHAP attribution | `pip install shap` |
| MLflow experiment tracking | `pip install mlflow` |
| River online learning | `pip install river` |
| MQTT / Kafka streaming | `pip install paho-mqtt kafka-python` |
| FastAPI REST + WebSocket | `pip install fastapi uvicorn` |
| Postgres backend | `pip install sqlalchemy psycopg2-binary` |
| Celery workers | `pip install celery redis` |
| PDF reports | `pip install reportlab` |
| Folium maps | `pip install folium streamlit-folium` |
| Prometheus / Sentry | `pip install prometheus-client sentry-sdk` |

## Expected CSV schema

Required: `timestamp`, `flight_id`. Optional ground-truth: `anomaly_label`
(`0` normal, `1` anomaly).

Suggested sensor columns (auto-detected when numeric): `altitude`, `speed`,
`battery_level`, `motor_temperature`, `latitude`, `longitude`,
`acceleration_x/y/z`, `heading`, `signal_strength`, `vertical_speed`,
`distance_to_home`, `gps_satellite_count`, `wind_speed`.

## Detectors

Isolation Forest · One-Class SVM · Local Outlier Factor · DBSCAN · MLP
Autoencoder · LSTM Autoencoder · Transformer · Ensemble.

## Preset datasets

`clean_cruise`, `battery_decay`, `motor_failure`, `gps_jamming`,
`storm_encounter`, `swarm_operation`, `mountain_survey`, `cargo_delivery`,
`compound_failure`, `long_endurance` — load from the Upload page or
`preset_datasets.load_preset(id)`.
