"""Flight Telemetry Anomaly Detection Dashboard — Streamlit entry point."""

from __future__ import annotations

import time
from datetime import datetime
from io import StringIO

import pandas as pd
import streamlit as st

from src import (
    anomaly_detection,
    audit,
    data_loader,
    drift_detection,
    eda,
    evaluation,
    experiment_tracking,
    explainability,
    fault_typology,
    feature_selection,
    feedback_store,
    flight_phase,
    hyperparameter_tuning,
    i18n,
    live_monitoring,
    maintenance,
    model_comparison,
    model_persistence,
    notifications,
    observability,
    pdf_report,
    preprocessing,
    preset_datasets,
    report_generator,
    shap_explainability,
    synthetic_data_generator,
    tenancy,
    visualization,
)
from src.config import CONFIG
from src.logger import get_logger
from src.optional_deps import has
from src.utils import format_percent


log = get_logger("ftad.app")
observability.init_sentry()


PAGE_KEYS = (
    "upload_dataset", "telemetry_overview", "time_series_analysis",
    "anomaly_detection", "model_comparison", "explainability",
    "drift_detection", "hyperparameter_tuning", "live_monitoring",
    "anomaly_report", "feedback_labeling", "map_view",
    "model_registry", "export_results", "settings",
)


def _init_state() -> None:
    defaults = {
        "raw_df": None,
        "summary": None,
        "prepared": None,
        "prepared_signature": None,
        "results": {},
        "active_model": None,
        "tuning_results": None,
        "stream_state": None,
        "stream_history": pd.DataFrame(),
        "tenant_id": "default",
        "locale": "en",
        "fast_mode": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    i18n.set_locale(st.session_state.locale)


def _dataset_signature(df: pd.DataFrame) -> tuple:
    """Cheap content fingerprint so cached results invalidate on real changes."""
    if df is None:
        return ("none",)
    return (len(df), int(df["flight_id"].nunique()),
            str(df["timestamp"].iloc[0]) if len(df) else "",
            str(df["timestamp"].iloc[-1]) if len(df) else "",
            tuple(df.columns), bool(st.session_state.get("fast_mode", False)))


@st.cache_data(show_spinner=False, max_entries=4)
def _cached_prepare(signature: tuple, df: pd.DataFrame, fast: bool):
    _ = signature  # used only to drive cache keying
    return preprocessing.prepare(df, fast=fast)


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_summarize(signature: tuple, df: pd.DataFrame):
    _ = signature
    return data_loader.summarize(df)


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_sensor_summary(signature: tuple, df: pd.DataFrame, cols: tuple):
    _ = signature
    return eda.sensor_summary(df, list(cols))


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_per_flight_stats(signature: tuple, df: pd.DataFrame, cols: tuple):
    _ = signature
    return eda.per_flight_stats(df, list(cols))


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_correlation(signature: tuple, df: pd.DataFrame, cols: tuple):
    _ = signature
    return visualization.correlation_heatmap(df, list(cols))


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_phase_detection(signature: tuple, df: pd.DataFrame):
    _ = signature
    return flight_phase.detect_phases(df)


def _set_dataset(df: pd.DataFrame) -> None:
    st.session_state.raw_df = df
    sig = _dataset_signature(df)
    st.session_state.summary = _cached_summarize(sig, df)
    st.session_state.prepared = None
    st.session_state.prepared_signature = None
    st.session_state.results = {}
    st.session_state.active_model = None
    st.session_state.tuning_results = None
    st.session_state.stream_state = None
    st.session_state.stream_history = pd.DataFrame()
    audit.record("dataset_loaded", actor="ui",
                 tenant_id=st.session_state.tenant_id, rows=len(df))


def _ensure_prepared() -> preprocessing.PreparedData:
    sig = _dataset_signature(st.session_state.raw_df)
    if (st.session_state.prepared is None
            or st.session_state.prepared_signature != sig):
        with st.spinner("Engineering features..."):
            st.session_state.prepared = _cached_prepare(
                sig, st.session_state.raw_df,
                st.session_state.get("fast_mode", False),
            )
            st.session_state.prepared_signature = sig
    return st.session_state.prepared


def _require_dataset() -> bool:
    if st.session_state.raw_df is None:
        st.info(i18n.t("no_dataset"))
        return False
    return True


def _page_upload() -> None:
    st.header(i18n.t("upload_dataset"))
    st.write(
        "Choose a **curated preset**, upload a CSV/Parquet, or generate "
        "fresh synthetic data with custom parameters."
    )

    tabs = st.tabs(["Curated presets", "Upload file", "Generate synthetic"])

    with tabs[0]:
        _render_presets_panel()

    with tabs[1]:
        uploaded = st.file_uploader("CSV or Parquet", type=["csv", "parquet", "pq"])
        if uploaded is not None:
            try:
                if uploaded.name.endswith((".parquet", ".pq")):
                    tmp = CONFIG.paths.data_dir / f"_upload_{uploaded.name}"
                    tmp.parent.mkdir(parents=True, exist_ok=True)
                    tmp.write_bytes(uploaded.read())
                    df = data_loader.load_parquet(tmp)
                else:
                    df = data_loader.load_csv(uploaded)
                _set_dataset(df)
                st.success(f"Loaded {len(df):,} rows.")
            except data_loader.DataValidationError as exc:
                st.error(str(exc))

    with tabs[2]:
        n_flights = st.number_input("Flights", min_value=1, max_value=20, value=5)
        samples = st.number_input("Samples per flight",
                                  min_value=60, max_value=5000, value=600)
        anomaly_ratio = st.slider("Anomaly ratio", 0.0, 0.2, 0.03, 0.005)
        seed = st.number_input("Random seed", min_value=0, max_value=10_000, value=42)
        if st.button("Generate", type="primary"):
            df = synthetic_data_generator.generate_dataset(
                n_flights=int(n_flights),
                samples_per_flight=int(samples),
                anomaly_ratio=float(anomaly_ratio),
                seed=int(seed),
            )
            _set_dataset(df)
            st.success(f"Generated {len(df):,} rows.")

    if st.session_state.raw_df is None:
        st.info("Pick a preset, upload a file, or generate one to continue.")
        return

    summary = st.session_state.summary
    st.divider()
    st.subheader("Dataset summary")
    cols = st.columns(4)
    cols[0].metric(i18n.t("rows"), f"{summary.n_rows:,}")
    cols[1].metric("Columns", summary.n_cols)
    cols[2].metric(i18n.t("flights"), summary.n_flights)
    cols[3].metric(i18n.t("missing"), format_percent(summary.missing_ratio))

    st.write("**Sensor columns**:", ", ".join(summary.sensor_columns) or "—")
    st.dataframe(st.session_state.raw_df.head(20), use_container_width=True)


_DIFFICULTY_BADGES = {
    "easy": ":green[easy]",
    "medium": ":orange[medium]",
    "hard": ":red[hard]",
}


def _render_presets_panel() -> None:
    st.caption(
        "10 curated scenarios spanning healthy baselines, mechanical failures, "
        "weather, GPS jamming, multi-fault cascades and long-endurance drift."
    )

    summary = preset_datasets.preset_summary_table()
    presets = preset_datasets.list_presets()
    options = {p.id: p for p in presets}

    chosen_id = st.selectbox(
        "Scenario",
        list(options.keys()),
        format_func=lambda k: f"{options[k].name}",
        key="preset_picker",
    )
    chosen = options[chosen_id]

    cols = st.columns([3, 1, 1])
    with cols[0]:
        st.markdown(f"**{chosen.name}** — {_DIFFICULTY_BADGES.get(chosen.difficulty, '')}")
        st.write(chosen.description)
        st.caption("Showcases: " + ", ".join(chosen.showcases))
    with cols[1]:
        st.metric("Flights", chosen.n_flights)
        st.metric("Samples/flight", chosen.samples_per_flight)
    with cols[2]:
        st.metric("Anomaly ratio", f"{chosen.anomaly_ratio:.0%}")

    if st.button("Load this preset", type="primary", key="load_preset_btn"):
        with st.spinner(f"Building preset '{chosen.name}'..."):
            df = preset_datasets.load_preset(chosen_id)
        _set_dataset(df)
        st.success(f"Loaded preset **{chosen.name}** — {len(df):,} rows, "
                   f"{int(df['anomaly_label'].sum())} labelled anomalies.")

    with st.expander("All presets at a glance"):
        st.dataframe(summary, use_container_width=True)
        cached_files = sorted((CONFIG.paths.data_dir / "samples").glob("*.csv")) \
            if (CONFIG.paths.data_dir / "samples").exists() else []
        if cached_files:
            st.caption(f"Pre-baked CSVs available under `{CONFIG.paths.data_dir / 'samples'}` "
                       f"({len(cached_files)} files).")
        if st.button("Pre-bake all preset CSVs to data/samples/", key="materialize_presets"):
            with st.spinner("Materializing presets..."):
                paths = preset_datasets.materialize_all()
            st.success(f"Wrote {len(paths)} files to `data/samples/`.")


def _page_overview() -> None:
    st.header(i18n.t("telemetry_overview"))
    if not _require_dataset():
        return

    df = st.session_state.raw_df
    summary = st.session_state.summary
    sig = _dataset_signature(df)
    cols_key = tuple(summary.sensor_columns)

    tagged = _cached_phase_detection(sig, df)
    st.subheader("Flight phase distribution")
    st.dataframe(flight_phase.phase_summary(tagged), use_container_width=True)

    st.subheader("Sensor statistics")
    st.dataframe(_cached_sensor_summary(sig, df, cols_key), use_container_width=True)

    st.subheader("Per-flight stats")
    st.dataframe(_cached_per_flight_stats(sig, df, cols_key), use_container_width=True)

    st.subheader("Missing values")
    missing_df = eda.missing_value_report(df)
    if missing_df.empty:
        st.success("No missing values.")
    else:
        st.dataframe(missing_df, use_container_width=True)

    st.subheader("Sensor correlation")
    st.plotly_chart(_cached_correlation(sig, df, cols_key), use_container_width=True)


def _page_time_series() -> None:
    st.header(i18n.t("time_series_analysis"))
    if not _require_dataset():
        return

    df = st.session_state.raw_df
    summary = st.session_state.summary
    sensor = st.selectbox("Sensor", summary.sensor_columns or ["altitude"])
    flights = ["All", *sorted(df["flight_id"].unique())]
    flight = st.selectbox(i18n.t("flights"), flights)

    overlay_df = df
    if st.session_state.active_model and st.session_state.active_model in st.session_state.results:
        overlay_df = st.session_state.results[st.session_state.active_model].df
        st.caption(f"Anomaly overlay: **{st.session_state.active_model}**")

    st.plotly_chart(visualization.time_series(overlay_df, sensor, flight_id=flight),
                    use_container_width=True)

    if "latitude" in df.columns and "longitude" in df.columns:
        tabs = st.tabs(["2D GPS", "3D trajectory"])
        with tabs[0]:
            st.plotly_chart(visualization.gps_route(overlay_df, flight_id=flight),
                            use_container_width=True)
        with tabs[1]:
            st.plotly_chart(visualization.trajectory_3d(overlay_df, flight_id=flight),
                            use_container_width=True)


def _page_anomaly_detection() -> None:
    st.header(i18n.t("anomaly_detection"))
    if not _require_dataset():
        return

    df = st.session_state.raw_df

    col1, col2 = st.columns([2, 1])
    with col1:
        model_name = st.selectbox(i18n.t("model"), anomaly_detection.SUPPORTED_MODELS)
    with col2:
        contamination = st.slider("Expected anomaly ratio", 0.005, 0.2,
                                  CONFIG.models.contamination, 0.005)

    if model_name in ("LSTM Autoencoder", "Transformer") and not has("torch"):
        st.warning("PyTorch not installed — install `torch` to use this model.")

    if st.button(i18n.t("run_detection"), type="primary"):
        with st.spinner(f"Running {model_name}..."):
            prepared = _ensure_prepared()
            kwargs: dict = {}
            if model_name in ("Isolation Forest", "Local Outlier Factor",
                              "Autoencoder", "Ensemble",
                              "LSTM Autoencoder", "Transformer"):
                kwargs["contamination"] = contamination
            elif model_name == "One-Class SVM":
                kwargs["nu"] = contamination
            with observability.time_detection(model_name, st.session_state.tenant_id):
                result = anomaly_detection.run_model(
                    model_name, prepared.df, prepared.feature_matrix,
                    feature_columns=prepared.feature_columns, **kwargs,
                )
            observability.record_detection(result, st.session_state.tenant_id)
            audit.record("model_run", actor="ui", tenant_id=st.session_state.tenant_id,
                         model=model_name, anomalies=result.anomaly_count)
            experiment_tracking.log_run(experiment_tracking.RunRecord(
                model_name=model_name,
                params={"contamination": contamination},
                metrics={"anomaly_count": float(result.anomaly_count),
                         "anomaly_ratio": float(result.anomaly_ratio)},
                tags={"tenant": st.session_state.tenant_id},
            ), estimator=result.estimator)
            st.session_state.results[model_name] = result
            st.session_state.active_model = model_name
            st.success(f"{model_name}: {result.anomaly_count} anomalies "
                       f"({format_percent(result.anomaly_ratio)}).")

    if st.session_state.active_model:
        result = st.session_state.results[st.session_state.active_model]
        st.subheader(f"Results — {result.model_name}")
        cols = st.columns(4)
        cols[0].metric(i18n.t("anomalies"), f"{result.anomaly_count:,}")
        cols[1].metric("Ratio", format_percent(result.anomaly_ratio))
        cols[2].metric("High-risk", f"{int((result.df['risk_level'] == 'High').sum()):,}")
        cols[3].metric("Overall risk", f"{report_generator.overall_risk_score(result.df):.2f}")

        tabs = st.tabs(["Score dist", "Per flight", "Risk levels", "Sensor view"])
        with tabs[0]:
            st.plotly_chart(visualization.anomaly_score_histogram(result.df),
                            use_container_width=True)
        with tabs[1]:
            st.plotly_chart(visualization.anomalies_per_flight(result.df),
                            use_container_width=True)
        with tabs[2]:
            st.plotly_chart(visualization.risk_level_pie(result.df), use_container_width=True)
        with tabs[3]:
            sensor_cols = data_loader.summarize(df).sensor_columns
            sensor = st.selectbox("Inspect sensor", sensor_cols, key="anomaly_sensor_pick")
            st.plotly_chart(visualization.time_series(result.df, sensor),
                            use_container_width=True)

        if result.estimator is not None:
            with st.expander(i18n.t("save_bundle")):
                paths = tenancy.tenant_paths(st.session_state.tenant_id)
                default_name = f"{result.model_name}_{datetime.now():%Y%m%d_%H%M%S}"
                save_name = st.text_input("Bundle name", value=default_name)
                if st.button("Save"):
                    prepared = _ensure_prepared()
                    path = model_persistence.save_bundle(
                        model_name=result.model_name,
                        estimator=result.estimator,
                        feature_columns=prepared.feature_columns,
                        scaler=prepared.scaler,
                        filename=save_name,
                        directory=paths.models_dir,
                    )
                    audit.record("model_saved", actor="ui",
                                 tenant_id=st.session_state.tenant_id,
                                 path=str(path))
                    st.success(f"Saved to {path}")


def _page_model_comparison() -> None:
    st.header(i18n.t("model_comparison"))
    if not _require_dataset():
        return
    df = st.session_state.raw_df

    if st.button(i18n.t("run_all_models"), type="primary"):
        with st.spinner("Training detectors..."):
            prepared = _ensure_prepared()
            for name in anomaly_detection.SUPPORTED_MODELS:
                if name in st.session_state.results:
                    continue
                if name in ("LSTM Autoencoder", "Transformer") and not has("torch"):
                    continue
                st.session_state.results[name] = anomaly_detection.run_model(
                    name, prepared.df, prepared.feature_matrix,
                    feature_columns=prepared.feature_columns,
                )
        st.success("Done.")

    if not st.session_state.results:
        st.info("Run a model first.")
        return

    y_true = df["anomaly_label"] if "anomaly_label" in df.columns else None
    table = model_comparison.compare(st.session_state.results.values(), y_true=y_true)
    st.dataframe(table, use_container_width=True)
    st.plotly_chart(visualization.model_comparison_bar(table), use_container_width=True)

    if y_true is None:
        st.info(
            "No `anomaly_label` column — only counts shown. "
            "Use a curated preset or generated data for full quality metrics."
        )
        return

    st.divider()
    st.subheader("Quality diagnostics — threshold-free metrics")
    st.caption(
        "F1 alone can mislead: it depends on the contamination threshold. "
        "**ROC-AUC** and **PR-AUC** measure how well the model *ranks* "
        "anomalies above normals (1.0 = perfect, 0.5 = random). "
        "**Best F1** is the F1 reachable with the optimal threshold."
    )
    quality = evaluation.quality_table(st.session_state.results.values(), y_true)
    st.dataframe(quality, use_container_width=True)

    # Per-model deep dive
    st.subheader("Inspect a single model")
    options = [r.model_name for r in st.session_state.results.values()]
    chosen = st.selectbox("Model", options, key="quality_inspect_model")
    result = next(r for r in st.session_state.results.values() if r.model_name == chosen)

    cols = st.columns(2)
    with cols[0]:
        roc_df, pr_df = evaluation.roc_pr_dataframes(result.df, y_true)
        st.plotly_chart(visualization.roc_curve_chart(roc_df, chosen),
                        use_container_width=True)
    with cols[1]:
        st.plotly_chart(visualization.precision_recall_chart(pr_df, chosen),
                        use_container_width=True)

    overlay = result.df.copy()
    overlay["anomaly_label"] = y_true.to_numpy()
    st.plotly_chart(visualization.score_distribution_by_class(overlay),
                    use_container_width=True)

    if "anomaly_type" in df.columns:
        st.subheader("Per-anomaly-type recall")
        breakdown = evaluation.per_anomaly_type_breakdown(result.df, df)
        if not breakdown.empty:
            st.dataframe(breakdown, use_container_width=True)

    with st.expander("Row alignment sanity check"):
        align = evaluation.alignment_check(result.df, df)
        st.json(align)
        if align["len_match"] and align["timestamp_mismatches"] == 0 \
                and align["flight_id_mismatches"] == 0 and align["label_preserved"]:
            st.success("Detector output is row-aligned with the source dataframe.")
        else:
            st.error("Alignment issue detected — quality metrics may be misleading.")


def _page_explainability() -> None:
    st.header(i18n.t("explainability"))
    if not _require_dataset() or not st.session_state.active_model:
        st.info("Run a model first.")
        return

    result = st.session_state.results[st.session_state.active_model]
    prepared = _ensure_prepared()

    tabs = st.tabs(["Z-score attribution", "SHAP values"])

    with tabs[0]:
        importance = explainability.global_feature_importance(result.df, prepared.feature_columns)
        st.plotly_chart(visualization.feature_importance_bar(importance),
                        use_container_width=True)
        top_k = st.slider("Top-k per row", 1, 6, 3)
        contrib = explainability.top_feature_contributors(
            result.df, prepared.feature_columns, top_k=top_k,
        )
        st.dataframe(contrib.head(200), use_container_width=True)

    with tabs[1]:
        if not shap_explainability.is_available():
            st.info("SHAP not installed. `pip install shap` to enable.")
        elif result.estimator is None:
            st.info("This model has no underlying estimator (e.g., Ensemble / Deep models).")
        else:
            with st.spinner("Computing SHAP values..."):
                shap_imp = shap_explainability.shap_importance_table(
                    result.estimator, prepared.feature_matrix, prepared.feature_columns,
                )
            if shap_imp.empty:
                st.info("SHAP could not produce values for this estimator.")
            else:
                shap_imp_view = shap_imp.rename(columns={"mean_abs_shap": "mean_abs_zscore"})
                st.plotly_chart(visualization.feature_importance_bar(shap_imp_view),
                                use_container_width=True)


def _page_drift() -> None:
    st.header(i18n.t("drift_detection"))
    if not _require_dataset():
        return

    df = st.session_state.raw_df
    if "flight_id" not in df.columns:
        st.info("Need flight_id for drift comparison.")
        return

    flights = sorted(df["flight_id"].unique())
    if len(flights) < 2:
        st.info("Need at least two flights to compare.")
        return

    ref_flight = st.selectbox("Reference flight", flights, index=0)
    cur_flight = st.selectbox("Current flight", flights, index=1)

    ref = df[df["flight_id"] == ref_flight]
    cur = df[df["flight_id"] == cur_flight]

    st.subheader("KS test + PSI per feature")
    drift = drift_detection.compare_windows(ref, cur, st.session_state.summary.sensor_columns)
    st.dataframe(drift, use_container_width=True)

    st.subheader("Page-Hinkley on a single sensor")
    sensor = st.selectbox("Sensor", st.session_state.summary.sensor_columns)
    if sensor:
        ph = drift_detection.page_hinkley_run(cur[sensor].to_numpy())
        st.line_chart(ph[["value", "cumsum"]])
        first_drift = ph[ph["drift"]].head(1)
        if not first_drift.empty:
            st.warning(f"Drift detected at step {int(first_drift.iloc[0]['step'])}.")
        else:
            st.success("No drift detected.")


def _page_tuning() -> None:
    st.header(i18n.t("hyperparameter_tuning"))
    if not _require_dataset():
        return

    df = st.session_state.raw_df
    if "anomaly_label" not in df.columns:
        st.warning("Tuning requires `anomaly_label` ground truth.")
        return

    if st.button("Run grid search", type="primary"):
        with st.spinner("Searching..."):
            prepared = _ensure_prepared()
            y = df["anomaly_label"].astype(int).to_numpy()
            st.session_state.tuning_results = hyperparameter_tuning.tune_all(
                prepared.df, prepared.feature_matrix, y,
            )
        st.success("Done.")

    if not st.session_state.tuning_results:
        return

    st.dataframe(hyperparameter_tuning.summary_table(st.session_state.tuning_results),
                 use_container_width=True)
    chosen = st.selectbox(i18n.t("model"), list(st.session_state.tuning_results.keys()))
    res = st.session_state.tuning_results[chosen]
    st.dataframe(res.grid, use_container_width=True)


def _page_live_monitoring() -> None:
    st.header(i18n.t("live_monitoring"))
    if not _require_dataset():
        return

    chunk_size = st.slider("Chunk size", 10, 500, 50, 10)
    delay_ms = st.slider("Delay (ms)", 0, 1000, 100, 50)
    warmup_ratio = st.slider("Warm-up ratio", 0.05, 0.6, 0.3, 0.05)

    sensor = st.selectbox("Live sensor", st.session_state.summary.sensor_columns or ["altitude"])
    start = st.button("Start stream", type="primary")
    reset = st.button("Reset")

    if reset:
        st.session_state.stream_state = None
        st.session_state.stream_history = pd.DataFrame()

    placeholder_metrics = st.empty()
    placeholder_chart = st.empty()
    placeholder_recent = st.empty()

    if start:
        prepared = _ensure_prepared()
        state = live_monitoring.fit_baseline(prepared.df, prepared.feature_columns,
                                             warmup_ratio=warmup_ratio)
        st.session_state.stream_state = state
        for chunk in live_monitoring.iter_chunks(prepared.df, chunk_size):
            scored = live_monitoring.score_chunk(state, chunk)
            with placeholder_metrics.container():
                cols = st.columns(3)
                cols[0].metric(i18n.t("rows"), f"{len(state.processed):,}")
                cols[1].metric(i18n.t("anomalies"), f"{state.total_anomalies:,}")
                cols[2].metric("Ratio",
                               format_percent(state.total_anomalies / max(1, len(state.processed))))
            placeholder_chart.plotly_chart(
                visualization.live_stream_chart(state.processed.tail(800), sensor),
                use_container_width=True,
            )
            placeholder_recent.dataframe(scored.tail(5), use_container_width=True)
            if delay_ms:
                time.sleep(delay_ms / 1000.0)
        st.success("Stream complete.")


def _page_report() -> None:
    st.header(i18n.t("anomaly_report"))
    if not st.session_state.active_model:
        st.info("Run a model first.")
        return

    result = st.session_state.results[st.session_state.active_model]
    df = result.df

    cols = st.columns(4)
    cols[0].metric(i18n.t("anomalies"), f"{result.anomaly_count:,}")
    cols[1].metric("Ratio", format_percent(result.anomaly_ratio))
    riskiest = report_generator.riskiest_flight(df)
    cols[2].metric("Riskiest flight", riskiest or "—")
    cols[3].metric("Overall risk", f"{report_generator.overall_risk_score(df):.2f}")

    st.subheader("Anomaly windows")
    windows = report_generator.find_anomaly_windows(df)
    st.dataframe(windows, use_container_width=True)

    st.subheader("Threshold-based alerts")
    alerts = report_generator.evaluate_alert_rules(df)
    st.dataframe(alerts, use_container_width=True)

    st.subheader("Fault typology")
    sensor_cols = st.session_state.summary.sensor_columns
    fault_table = fault_typology.classify_anomalies(df, sensor_cols)
    st.dataframe(fault_table, use_container_width=True)

    st.subheader("Maintenance recommendations")
    rec = maintenance.recommend(df)
    st.dataframe(rec, use_container_width=True)

    st.subheader("Notification channels")
    dispatcher = notifications.NotificationDispatcher()
    channel_status = {c.name: c.enabled for c in dispatcher.channels}
    st.write(channel_status)
    if st.button("Send test critical alert"):
        result_map = dispatcher.send(notifications.Alert(
            severity="critical", title="Test alert",
            body="Manual notification test from dashboard.",
            metadata={"tenant": st.session_state.tenant_id},
        ))
        st.write(result_map)

    if has("reportlab"):
        st.subheader("PDF report")
        if st.button("Generate PDF"):
            pdf_bytes = pdf_report.build_pdf(
                dataset_label="Dashboard session",
                model_name=result.model_name,
                result_df=df,
                feature_columns=st.session_state.prepared.feature_columns
                    if st.session_state.prepared else None,
                sensor_columns=sensor_cols,
            )
            st.download_button("Download PDF", data=pdf_bytes,
                               file_name=f"ftad_report_{datetime.now():%Y%m%d_%H%M%S}.pdf",
                               mime="application/pdf")


def _page_feedback() -> None:
    st.header(i18n.t("feedback_labeling"))
    if not st.session_state.active_model:
        st.info("Run a model first.")
        return
    result = st.session_state.results[st.session_state.active_model]
    df = result.df[result.df["is_anomaly"] == 1].head(50)
    if df.empty:
        st.info("No anomalies detected.")
        return

    st.write("Label each anomaly to feed back into future training:")
    chosen_idx = st.selectbox("Pick a row", df.index.tolist())
    row = df.loc[chosen_idx]
    cols = st.columns(2)
    cols[0].write(f"Flight: **{row.get('flight_id')}**")
    cols[0].write(f"Time: **{row.get('timestamp')}**")
    cols[1].write(f"Score: **{row.get('anomaly_score'):.3f}**")
    cols[1].write(f"Risk: **{row.get('risk_level')}**")

    verdict = st.radio("Verdict", feedback_store.VERDICTS, horizontal=True)
    notes = st.text_input("Notes")
    if st.button("Save feedback"):
        feedback_store.record(feedback_store.FeedbackEntry(
            tenant_id=st.session_state.tenant_id,
            flight_id=str(row.get("flight_id")),
            timestamp=str(row.get("timestamp")),
            model_name=result.model_name,
            verdict=verdict,
            notes=notes,
        ))
        audit.record("feedback_recorded", actor="ui",
                     tenant_id=st.session_state.tenant_id, verdict=verdict)
        st.success("Saved.")

    st.subheader("Existing feedback")
    st.dataframe(feedback_store.label_summary(st.session_state.tenant_id),
                 use_container_width=True)


def _page_map() -> None:
    from src import maps
    st.header(i18n.t("map_view"))
    if not _require_dataset():
        return
    df = st.session_state.raw_df
    overlay = (st.session_state.results[st.session_state.active_model].df
               if st.session_state.active_model
               else df)
    flights = ["All", *sorted(df["flight_id"].unique())]
    flight = st.selectbox(i18n.t("flights"), flights)

    if maps.folium_available():
        try:
            from streamlit_folium import st_folium  # type: ignore[import-not-found]
            fmap = maps.flight_route_folium(overlay, flight_id=flight)
            st_folium(fmap, height=600, use_container_width=True)
            return
        except ImportError:
            pass

    st.info("Folium not installed — falling back to Plotly Mapbox view.")
    st.plotly_chart(maps.flight_route_plotly_mapbox(overlay, flight_id=flight),
                    use_container_width=True)


def _page_model_registry() -> None:
    st.header(i18n.t("model_registry"))
    paths = tenancy.tenant_paths(st.session_state.tenant_id)
    bundles = model_persistence.list_bundles(directory=paths.models_dir)
    if not bundles:
        st.info("No saved models yet.")
        return

    rows = []
    for p in bundles:
        try:
            b = model_persistence.load_bundle(p)
            rows.append({"file": p.name, "model": b.model_name,
                         "features": len(b.feature_columns), "saved_at": b.saved_at})
        except Exception as exc:
            rows.append({"file": p.name, "model": "—", "features": 0, "saved_at": str(exc)})

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    to_delete = st.selectbox("Bundle to delete", [p.name for p in bundles])
    if st.button("Delete"):
        target = paths.models_dir / to_delete
        model_persistence.delete_bundle(target)
        audit.record("model_deleted", actor="ui",
                     tenant_id=st.session_state.tenant_id, file=to_delete)
        st.rerun()


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def _page_export() -> None:
    st.header(i18n.t("export_results"))
    if not _require_dataset():
        return
    df = st.session_state.raw_df
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    st.download_button("Raw dataset CSV", data=_csv_bytes(df),
                       file_name=f"telemetry_raw_{tag}.csv", mime="text/csv")
    if st.session_state.prepared is not None:
        st.download_button("Processed dataset CSV",
                           data=_csv_bytes(st.session_state.prepared.df),
                           file_name=f"processed_{tag}.csv", mime="text/csv")
    for name, result in st.session_state.results.items():
        st.download_button(f"{name} results", data=_csv_bytes(result.df),
                           file_name=f"anomaly_{name.replace(' ', '_').lower()}_{tag}.csv",
                           mime="text/csv", key=f"dl_{name}")

    st.subheader("Audit log")
    audit_df = audit.load_all()
    if not audit_df.empty:
        st.dataframe(audit_df.head(50), use_container_width=True)


def _page_settings() -> None:
    st.header(i18n.t("settings"))
    locale = st.selectbox(i18n.t("language"), ["en", "tr"],
                          index=0 if st.session_state.locale == "en" else 1)
    if locale != st.session_state.locale:
        st.session_state.locale = locale
        i18n.set_locale(locale)
        st.rerun()

    tenant = st.text_input("Tenant ID", value=st.session_state.tenant_id)
    if tenant != st.session_state.tenant_id:
        st.session_state.tenant_id = tenant
        audit.record("tenant_switched", actor="ui", tenant_id=tenant)

    st.subheader("Feature selection preview")
    if st.session_state.prepared is not None and st.button("Run variance + mutual-info selection"):
        prepared = st.session_state.prepared
        y = (st.session_state.raw_df["anomaly_label"].astype(int).to_numpy()
             if "anomaly_label" in st.session_state.raw_df.columns else None)
        keep, table = feature_selection.auto_select(
            prepared.feature_matrix, prepared.feature_columns, y, top_k=25,
        )
        st.write(f"Kept {len(keep)} features")
        st.dataframe(table.head(50), use_container_width=True)

    st.subheader("Audit log (recent)")
    audit_df = audit.load_all()
    if not audit_df.empty:
        st.dataframe(audit_df.head(20), use_container_width=True)


PAGE_HANDLERS = {
    "upload_dataset": _page_upload,
    "telemetry_overview": _page_overview,
    "time_series_analysis": _page_time_series,
    "anomaly_detection": _page_anomaly_detection,
    "model_comparison": _page_model_comparison,
    "explainability": _page_explainability,
    "drift_detection": _page_drift,
    "hyperparameter_tuning": _page_tuning,
    "live_monitoring": _page_live_monitoring,
    "anomaly_report": _page_report,
    "feedback_labeling": _page_feedback,
    "map_view": _page_map,
    "model_registry": _page_model_registry,
    "export_results": _page_export,
    "settings": _page_settings,
}


def main() -> None:
    st.set_page_config(page_title="Flight Telemetry Anomaly Detection",
                       page_icon=":airplane:", layout="wide")
    _init_state()

    st.sidebar.title("Flight Telemetry")
    st.sidebar.caption(f"Tenant: {st.session_state.tenant_id}")
    page_key = st.sidebar.radio("Navigate", PAGE_KEYS,
                                format_func=lambda k: i18n.t(k))
    st.sidebar.divider()

    prev_fast = st.session_state.get("fast_mode", False)
    fast_mode = st.sidebar.toggle(
        "Fast mode",
        value=prev_fast,
        help="Skip FFT + interaction features. Trades some detection power for ~2× faster preprocessing.",
    )
    if fast_mode != prev_fast:
        st.session_state.fast_mode = fast_mode
        st.session_state.prepared = None
        st.session_state.prepared_signature = None
        st.session_state.results = {}
        st.session_state.active_model = None
    st.session_state.fast_mode = fast_mode
    if st.session_state.summary is not None:
        s = st.session_state.summary
        st.sidebar.write(f"**{i18n.t('rows')}:** {s.n_rows:,}")
        st.sidebar.write(f"**{i18n.t('flights')}:** {s.n_flights}")
        st.sidebar.write(f"**{i18n.t('missing')}:** {format_percent(s.missing_ratio)}")
        if st.session_state.active_model:
            st.sidebar.write(f"**Active:** {st.session_state.active_model}")
        if st.session_state.prepared is not None:
            st.sidebar.write(f"**Features:** {len(st.session_state.prepared.feature_columns)}")

    PAGE_HANDLERS[page_key]()


if __name__ == "__main__":
    main()
