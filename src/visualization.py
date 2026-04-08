"""Plotly visualizations for telemetry exploration and anomaly review."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


_LAYOUT_DEFAULTS = dict(margin=dict(l=20, r=20, t=50, b=20))


def time_series(
    df: pd.DataFrame,
    sensor: str,
    flight_id: str | None = None,
    show_anomalies: bool = True,
) -> go.Figure:
    """Plot a sensor over time, optionally overlaying detected anomalies."""
    plot_df = df if flight_id in (None, "All") else df[df["flight_id"] == flight_id]
    fig = px.line(
        plot_df,
        x="timestamp",
        y=sensor,
        color="flight_id",
        title=f"{sensor} over time",
    )
    if show_anomalies and "is_anomaly" in plot_df.columns:
        anomalies = plot_df[plot_df["is_anomaly"] == 1]
        if not anomalies.empty:
            fig.add_trace(
                go.Scatter(
                    x=anomalies["timestamp"],
                    y=anomalies[sensor],
                    mode="markers",
                    name="Anomaly",
                    marker=dict(color="red", size=8, symbol="x"),
                )
            )
    fig.update_layout(height=420, **_LAYOUT_DEFAULTS)
    return fig


def gps_route(df: pd.DataFrame, flight_id: str | None = None) -> go.Figure:
    """2D scatter of GPS coordinates colored by flight or anomaly status."""
    plot_df = df if flight_id in (None, "All") else df[df["flight_id"] == flight_id]
    color_col = "is_anomaly" if "is_anomaly" in plot_df.columns else "flight_id"
    fig = px.scatter(
        plot_df,
        x="longitude",
        y="latitude",
        color=color_col,
        hover_data=["timestamp", "flight_id"],
        title="GPS route" + (f" — {flight_id}" if flight_id and flight_id != "All" else ""),
    )
    fig.update_layout(height=500, **_LAYOUT_DEFAULTS)
    return fig


def trajectory_3d(df: pd.DataFrame, flight_id: str | None = None) -> go.Figure:
    """3D trajectory: longitude × latitude × altitude, colored by anomaly."""
    plot_df = df if flight_id in (None, "All") else df[df["flight_id"] == flight_id]
    needed = {"longitude", "latitude", "altitude"}
    if not needed.issubset(plot_df.columns):
        return go.Figure()
    color_col = "is_anomaly" if "is_anomaly" in plot_df.columns else "flight_id"
    fig = px.scatter_3d(
        plot_df,
        x="longitude",
        y="latitude",
        z="altitude",
        color=color_col,
        hover_data=["timestamp", "flight_id"],
        title="3D flight trajectory" + (f" — {flight_id}" if flight_id and flight_id != "All" else ""),
    )
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(height=620, **_LAYOUT_DEFAULTS)
    return fig


def anomaly_score_histogram(df: pd.DataFrame) -> go.Figure:
    if "anomaly_score" not in df.columns:
        return go.Figure()
    fig = px.histogram(
        df,
        x="anomaly_score",
        nbins=40,
        color="risk_level" if "risk_level" in df.columns else None,
        title="Anomaly score distribution",
        category_orders={"risk_level": ["Low", "Medium", "High"]},
    )
    fig.update_layout(height=380, **_LAYOUT_DEFAULTS)
    return fig


def anomalies_per_flight(df: pd.DataFrame) -> go.Figure:
    if "is_anomaly" not in df.columns:
        return go.Figure()
    counts = (
        df.groupby("flight_id")["is_anomaly"]
        .sum()
        .reset_index()
        .rename(columns={"is_anomaly": "anomaly_count"})
    )
    fig = px.bar(
        counts,
        x="flight_id",
        y="anomaly_count",
        title="Detected anomalies per flight",
        text_auto=True,
    )
    fig.update_layout(height=360, **_LAYOUT_DEFAULTS)
    return fig


def model_comparison_bar(comparison_df: pd.DataFrame) -> go.Figure:
    """Bar chart of F1-score (or detected count) per model."""
    metric = "F1-score" if "F1-score" in comparison_df.columns else "Detected anomalies"
    fig = px.bar(
        comparison_df,
        x="Model",
        y=metric,
        color="Model",
        text_auto=True,
        title=f"Model comparison — {metric}",
    )
    fig.update_layout(height=380, showlegend=False, **_LAYOUT_DEFAULTS)
    return fig


def correlation_heatmap(df: pd.DataFrame, columns: list[str]) -> go.Figure:
    if not columns:
        return go.Figure()
    corr = df[columns].corr().round(2)
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Sensor correlation",
    )
    fig.update_layout(height=520, **_LAYOUT_DEFAULTS)
    return fig


def feature_importance_bar(importance_df: pd.DataFrame, top_k: int = 15) -> go.Figure:
    """Bar chart of average |z-score| contribution per feature (from explainability)."""
    if importance_df.empty:
        return go.Figure()
    plot_df = importance_df.head(top_k)
    fig = px.bar(
        plot_df.iloc[::-1],
        x="mean_abs_zscore",
        y="feature",
        orientation="h",
        title="Top contributing features (mean |z-score| during anomalies)",
        text_auto=".2f",
    )
    fig.update_layout(height=420, **_LAYOUT_DEFAULTS)
    return fig


def risk_level_pie(df: pd.DataFrame) -> go.Figure:
    if "risk_level" not in df.columns:
        return go.Figure()
    counts = df["risk_level"].value_counts().reset_index()
    counts.columns = ["risk_level", "count"]
    fig = px.pie(
        counts,
        names="risk_level",
        values="count",
        title="Risk-level distribution",
        category_orders={"risk_level": ["Low", "Medium", "High"]},
        color="risk_level",
        color_discrete_map={"Low": "#2ca02c", "Medium": "#ff7f0e", "High": "#d62728"},
    )
    fig.update_layout(height=380, **_LAYOUT_DEFAULTS)
    return fig


def live_stream_chart(df: pd.DataFrame, sensor: str) -> go.Figure:
    """Compact live-stream view: sensor line + red anomaly markers."""
    if df.empty or sensor not in df.columns:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df[sensor],
        mode="lines", name=sensor, line=dict(color="#1f77b4"),
    ))
    if "is_anomaly" in df.columns:
        anom = df[df["is_anomaly"] == 1]
        if not anom.empty:
            fig.add_trace(go.Scatter(
                x=anom["timestamp"], y=anom[sensor],
                mode="markers", name="Anomaly",
                marker=dict(color="red", size=9, symbol="x"),
            ))
    fig.update_layout(height=340, title=f"Live — {sensor}", **_LAYOUT_DEFAULTS)
    return fig


def roc_curve_chart(roc_df: pd.DataFrame, model_name: str = "model") -> go.Figure:
    """ROC curve with diagonal reference line."""
    if roc_df.empty:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=roc_df["fpr"], y=roc_df["tpr"], mode="lines",
        name=model_name, line=dict(width=2),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random",
        line=dict(color="grey", dash="dash"),
    ))
    fig.update_layout(
        title="ROC curve",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        height=380, **_LAYOUT_DEFAULTS,
    )
    return fig


def precision_recall_chart(pr_df: pd.DataFrame, model_name: str = "model") -> go.Figure:
    """Precision-recall curve."""
    if pr_df.empty:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pr_df["recall"], y=pr_df["precision"], mode="lines",
        name=model_name, line=dict(width=2),
    ))
    fig.update_layout(
        title="Precision-recall curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=380, **_LAYOUT_DEFAULTS,
    )
    return fig


def score_distribution_by_class(
    df: pd.DataFrame, y_true_col: str = "anomaly_label",
) -> go.Figure:
    """Overlaid histogram of anomaly_score split by ground-truth label."""
    if "anomaly_score" not in df.columns or y_true_col not in df.columns:
        return go.Figure()
    fig = px.histogram(
        df.assign(label=df[y_true_col].map({0: "normal", 1: "anomaly"})),
        x="anomaly_score", color="label", nbins=50, barmode="overlay", opacity=0.6,
        category_orders={"label": ["normal", "anomaly"]},
        color_discrete_map={"normal": "#1f77b4", "anomaly": "#d62728"},
        title="Score distribution by true label",
    )
    fig.update_layout(height=380, **_LAYOUT_DEFAULTS)
    return fig


def tuning_grid_heatmap(grid: pd.DataFrame, x: str, y: str, value: str = "f1") -> go.Figure:
    """Heatmap of tuning grid F1 across two hyperparameters."""
    if grid.empty or x not in grid.columns or y not in grid.columns:
        return go.Figure()
    pivot = grid.pivot_table(index=y, columns=x, values=value)
    fig = px.imshow(
        pivot,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Viridis",
        title=f"Tuning grid — {value} by {x} × {y}",
    )
    fig.update_layout(height=420, **_LAYOUT_DEFAULTS)
    return fig
