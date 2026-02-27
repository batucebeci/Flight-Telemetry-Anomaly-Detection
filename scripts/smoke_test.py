"""End-to-end smoke test: data → preprocessing → detection → tuning → persistence."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import (
    anomaly_detection,
    audit,
    data_loader,
    drift_detection,
    explainability,
    fault_typology,
    feature_selection,
    flight_phase,
    hyperparameter_tuning,
    live_monitoring,
    maintenance,
    model_comparison,
    model_persistence,
    online_learning,
    preprocessing,
    report_generator,
    synthetic_data_generator,
)
from src.config import ensure_runtime_dirs


def main() -> None:
    ensure_runtime_dirs()

    print("=== Generating synthetic dataset ===")
    df = synthetic_data_generator.generate_dataset(
        n_flights=3,
        samples_per_flight=300,
        anomaly_ratio=0.05,
        seed=7,
    )
    print(f"Rows: {len(df):,} | Anomalies (label): {int(df['anomaly_label'].sum())}")

    print("\n=== CSV roundtrip ===")
    df.to_csv("data/_smoke.csv", index=False)
    loaded = data_loader.load_csv("data/_smoke.csv")
    summary = data_loader.summarize(loaded)
    print(f"  rows={summary.n_rows} flights={summary.n_flights} "
          f"missing={summary.missing_ratio:.4f}")

    print("\n=== Preprocessing ===")
    prepared = preprocessing.prepare(loaded)
    print(f"  features ({len(prepared.feature_columns)}): "
          f"{prepared.feature_columns[:8]}...")
    print(f"  feature_matrix shape: {prepared.feature_matrix.shape}")

    print("\n=== Running all detectors ===")
    results = {}
    for name in anomaly_detection.SUPPORTED_MODELS:
        result = anomaly_detection.run_model(
            name, prepared.df, prepared.feature_matrix,
            feature_columns=prepared.feature_columns,
        )
        results[name] = result
        print(f"  {name}: count={result.anomaly_count} "
              f"ratio={result.anomaly_ratio:.4f}")

    print("\n=== Model comparison ===")
    table = model_comparison.compare(results.values(), y_true=loaded["anomaly_label"])
    print(table.to_string(index=False))

    if_result = results["Isolation Forest"]

    print("\n=== Anomaly windows (Isolation Forest) ===")
    windows = report_generator.find_anomaly_windows(if_result.df)
    print(windows.head().to_string(index=False) if not windows.empty else "  (none)")

    print("\n=== Top feature contributors ===")
    contrib = explainability.global_feature_importance(if_result.df, prepared.feature_columns)
    print(contrib.head(6).to_string(index=False))

    print("\n=== Alert rules ===")
    alerts = report_generator.evaluate_alert_rules(if_result.df)
    print(alerts.head().to_string(index=False) if not alerts.empty else "  (none)")

    print("\n=== Hyperparameter tuning (Isolation Forest only for speed) ===")
    tuning = hyperparameter_tuning.tune_isolation_forest(
        prepared.df, prepared.feature_matrix,
        loaded["anomaly_label"].to_numpy(),
    )
    print(f"  best params: {tuning.best_params} | F1={tuning.best_f1:.4f}")

    print("\n=== Streaming simulation ===")
    state = live_monitoring.fit_baseline(prepared.df, prepared.feature_columns)
    for chunk in live_monitoring.iter_chunks(prepared.df, chunk_size=200):
        live_monitoring.score_chunk(state, chunk)
    print(f"  streamed {len(state.processed)} rows | total anomalies={state.total_anomalies}")

    print("\n=== Model persistence ===")
    path = model_persistence.save_bundle(
        model_name=if_result.model_name,
        estimator=if_result.estimator,
        feature_columns=prepared.feature_columns,
        scaler=prepared.scaler,
        filename="smoke_iforest",
    )
    bundle = model_persistence.load_bundle(path)
    print(f"  saved & reloaded: {bundle.model_name} ({len(bundle.feature_columns)} features)")

    print("\n=== Flight phase detection ===")
    tagged = flight_phase.detect_phases(loaded)
    print(flight_phase.phase_summary(tagged).to_string(index=False))

    print("\n=== Fault typology ===")
    fault_table = fault_typology.classify_anomalies(
        if_result.df, summary.sensor_columns,
    )
    print(fault_table.head(5).to_string(index=False)
          if not fault_table.empty else "  (none)")

    print("\n=== Maintenance recommendations ===")
    recs = maintenance.recommend(if_result.df)
    print(recs.head(3).to_string(index=False) if not recs.empty else "  (none)")

    print("\n=== Drift detection (flight 1 vs flight 2) ===")
    flights = sorted(loaded["flight_id"].unique())
    if len(flights) >= 2:
        drift = drift_detection.compare_windows(
            loaded[loaded["flight_id"] == flights[0]],
            loaded[loaded["flight_id"] == flights[1]],
            summary.sensor_columns,
        )
        print(drift.head(5).to_string(index=False))

    print("\n=== Online learning ===")
    online_df = online_learning.stream_dataframe(
        prepared.df.head(200), prepared.feature_columns[:5],
    )
    print(f"  online flagged {int(online_df['is_anomaly'].sum())} of 200")

    print("\n=== Feature selection ===")
    keep, _ = feature_selection.auto_select(
        prepared.feature_matrix, prepared.feature_columns,
        loaded["anomaly_label"].to_numpy(), top_k=10,
    )
    print(f"  selected {len(keep)} features: {keep[:5]}...")

    print("\n=== Audit log ===")
    audit.record("smoke_test", actor="ci", tenant_id="default", rows=len(loaded))
    print(f"  audit entries: {len(audit.load_all())}")

    print("\nSMOKE_TEST_OK")


if __name__ == "__main__":
    main()
