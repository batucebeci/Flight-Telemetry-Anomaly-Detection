from src import audit, feedback_store


def test_audit_record_and_load(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.CONFIG.paths, "logs_dir", tmp_path) if False else None
    from src import config
    monkeypatch.setattr(config.CONFIG.paths.__class__, "logs_dir",
                        property(lambda self: tmp_path)) if False else None
    # easier path: monkeypatch the _path function
    monkeypatch.setattr(audit, "_path", lambda: tmp_path / "audit.jsonl")

    audit.record("test_action", actor="t", tenant_id="x", flag=True)
    df = audit.load_all()
    assert len(df) >= 1
    assert "test_action" in df["action"].tolist()


def test_feedback_round_trip(tmp_path, monkeypatch):
    from src import tenancy
    target = tmp_path / "default" / "reports"
    target.mkdir(parents=True)

    def fake_paths(tenant_id="default"):
        tp = tenancy.TenantPaths(
            tenant_id=tenant_id,
            models_dir=tmp_path / "models",
            outputs_dir=tmp_path / "outputs",
            reports_dir=target,
            processed_dir=tmp_path / "processed",
            anomalies_dir=tmp_path / "anomalies",
        )
        tp.ensure()
        return tp

    monkeypatch.setattr(feedback_store, "tenant_paths", fake_paths)
    feedback_store.record(feedback_store.FeedbackEntry(
        tenant_id="default", flight_id="F1", timestamp="2026-01-01",
        model_name="Isolation Forest", verdict="true_positive",
    ))
    loaded = feedback_store.load_all("default")
    assert len(loaded) == 1
    assert loaded.iloc[0]["verdict"] == "true_positive"
