from src import anomaly_detection, report_generator


def test_anomaly_windows_grouping(prepared_small):
    result = anomaly_detection.detect_isolation_forest(
        prepared_small.df, prepared_small.feature_matrix, contamination=0.05,
    )
    windows = report_generator.find_anomaly_windows(result.df)
    if result.anomaly_count == 0:
        assert windows.empty
    else:
        assert (windows["duration_s"] >= 1).all()
        assert (windows["row_count"] >= 1).all()


def test_overall_risk_score_range(prepared_small):
    result = anomaly_detection.detect_isolation_forest(
        prepared_small.df, prepared_small.feature_matrix, contamination=0.05,
    )
    score = report_generator.overall_risk_score(result.df)
    assert 0.0 <= score <= 1.0


def test_alert_rules_fire(small_dataset):
    df = small_dataset.copy()
    df.loc[df.index[:3], "battery_level"] = 5.0
    alerts = report_generator.evaluate_alert_rules(df)
    assert "Critical battery" in set(alerts["rule"])


def test_alert_rules_no_op_when_clean(small_dataset):
    clean = small_dataset.copy()
    clean["battery_level"] = 80.0
    clean["motor_temperature"] = 50.0
    clean["signal_strength"] = 90.0
    clean["gps_satellite_count"] = 12
    clean["wind_speed"] = 4.0
    alerts = report_generator.evaluate_alert_rules(clean)
    assert alerts.empty
