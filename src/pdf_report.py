"""PDF report generation via ReportLab."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd

from . import report_generator
from .logger import get_logger
from .optional_deps import require


log = get_logger(__name__)


def build_pdf(
    dataset_label: str,
    model_name: str,
    result_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    sensor_columns: list[str] | None = None,
) -> bytes:
    """Return the PDF bytes for download."""
    reportlab = require("reportlab")
    from reportlab.lib.pagesizes import A4  # type: ignore[import-not-found]
    from reportlab.lib.styles import getSampleStyleSheet  # type: ignore[import-not-found]
    from reportlab.lib import colors  # type: ignore[import-not-found]
    from reportlab.platypus import (  # type: ignore[import-not-found]
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    )

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        title="Flight Telemetry Anomaly Report",
        author="FTAD",
        rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36,
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Flight Telemetry Anomaly Report", styles["Title"]))
    story.append(Paragraph(
        f"Dataset: <b>{dataset_label}</b> | Model: <b>{model_name}</b> | "
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        styles["Normal"],
    ))
    story.append(Spacer(1, 12))

    total_rows = len(result_df)
    anomaly_count = int(result_df.get("is_anomaly", pd.Series([0])).sum())
    overall = report_generator.overall_risk_score(result_df)
    kpi_data = [
        ["Total rows", "Anomalies", "Ratio", "Overall risk"],
        [
            f"{total_rows:,}",
            f"{anomaly_count:,}",
            f"{anomaly_count / max(1, total_rows):.2%}",
            f"{overall:.2f}",
        ],
    ]
    kpi_table = Table(kpi_data, hAlign="LEFT")
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f77b4")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTSIZE", (0, 1), (-1, 1), 14),
    ]))
    story.append(kpi_table)
    story.append(Spacer(1, 18))

    story.append(Paragraph("Top anomaly windows", styles["Heading2"]))
    windows = report_generator.find_anomaly_windows(result_df).head(10)
    if windows.empty:
        story.append(Paragraph("No anomaly windows detected.", styles["Normal"]))
    else:
        rows = [["Flight", "Start", "End", "Duration (s)", "Rows", "Peak score"]]
        for _, w in windows.iterrows():
            rows.append([
                w["flight_id"], w["start_time"].strftime("%H:%M:%S"),
                w["end_time"].strftime("%H:%M:%S"),
                f"{w['duration_s']:.0f}", f"{w['row_count']:.0f}",
                f"{w['max_score']:.3f}",
            ])
        t = Table(rows, hAlign="LEFT")
        t.setStyle(_table_style())
        story.append(t)
    story.append(Spacer(1, 16))

    if sensor_columns:
        story.append(Paragraph("Riskiest sensors", styles["Heading2"]))
        risky = report_generator.riskiest_sensors(result_df, sensor_columns)
        if not risky.empty:
            rows = [["Sensor", "Mean |z-score|", "Anomaly rows"]]
            for _, r in risky.iterrows():
                rows.append([r["sensor"], f"{r['mean_abs_zscore']:.3f}",
                             f"{r['anomaly_rows']}"])
            t = Table(rows, hAlign="LEFT")
            t.setStyle(_table_style())
            story.append(t)
        story.append(Spacer(1, 16))

    story.append(Paragraph("Fired alert rules", styles["Heading2"]))
    alerts = report_generator.evaluate_alert_rules(result_df)
    if alerts.empty:
        story.append(Paragraph("No threshold rules fired.", styles["Normal"]))
    else:
        rows = [["Rule", "Severity", "Flight", "Value", "Threshold"]]
        for _, a in alerts.head(20).iterrows():
            rows.append([a["rule"], a["severity"], a["flight_id"],
                         f"{a['value']:.2f}", f"{a['threshold']:.2f}"])
        t = Table(rows, hAlign="LEFT")
        t.setStyle(_table_style())
        story.append(t)
    story.append(Spacer(1, 16))

    story.append(Paragraph("Highlights", styles["Heading2"]))
    for line in report_generator.human_summary(windows):
        story.append(Paragraph(f"• {line}", styles["Normal"]))

    doc.build(story)
    return buffer.getvalue()


def _table_style():
    reportlab = require("reportlab")
    from reportlab.lib import colors  # type: ignore[import-not-found]
    from reportlab.platypus import TableStyle  # type: ignore[import-not-found]
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dddddd")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
    ])


def save_pdf(path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf_bytes = build_pdf(**kwargs)
    path.write_bytes(pdf_bytes)
    return path
