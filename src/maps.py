"""Folium / Mapbox map renderers for flight routes."""

from __future__ import annotations

import os

import pandas as pd

from .logger import get_logger
from .optional_deps import has, require


log = get_logger(__name__)


def flight_route_folium(df: pd.DataFrame, flight_id: str | None = None):
    """Return a Folium map with the flight route + anomaly markers."""
    folium = require("folium")
    plot_df = df if flight_id in (None, "All") else df[df["flight_id"] == flight_id]
    if plot_df.empty or "latitude" not in plot_df.columns:
        center = [40.7654, 29.9401]
    else:
        center = [plot_df["latitude"].mean(), plot_df["longitude"].mean()]

    fmap = folium.Map(location=center, zoom_start=14, tiles="OpenStreetMap")

    if not plot_df.empty:
        coords = list(zip(plot_df["latitude"], plot_df["longitude"]))
        folium.PolyLine(coords, color="#1f77b4", weight=3, opacity=0.7).add_to(fmap)

        if "is_anomaly" in plot_df.columns:
            anomalies = plot_df[plot_df["is_anomaly"] == 1]
            for _, row in anomalies.iterrows():
                color = ("#d62728" if row.get("risk_level") == "High"
                         else "#ff7f0e" if row.get("risk_level") == "Medium" else "#2ca02c")
                folium.CircleMarker(
                    location=[row["latitude"], row["longitude"]],
                    radius=5, color=color, fill=True, fill_color=color, fill_opacity=0.8,
                    popup=f"{row.get('flight_id', '')} score={row.get('anomaly_score', 0):.3f}",
                ).add_to(fmap)

        folium.Marker(
            location=coords[0], icon=folium.Icon(color="green", icon="play"),
            popup="Start",
        ).add_to(fmap)
        folium.Marker(
            location=coords[-1], icon=folium.Icon(color="red", icon="stop"),
            popup="End",
        ).add_to(fmap)
    return fmap


def flight_route_plotly_mapbox(df: pd.DataFrame, flight_id: str | None = None):
    """Mapbox-tiled scatter (requires ``FTAD_MAPBOX_TOKEN``)."""
    plotly_express = require("plotly.express")
    px = plotly_express
    token = os.getenv("FTAD_MAPBOX_TOKEN")
    plot_df = df if flight_id in (None, "All") else df[df["flight_id"] == flight_id]
    color = "is_anomaly" if "is_anomaly" in plot_df.columns else "flight_id"
    fig = px.scatter_mapbox(
        plot_df, lat="latitude", lon="longitude", color=color,
        hover_data=["timestamp", "flight_id"],
        zoom=13, height=620, mapbox_style="open-street-map" if not token else "streets",
    )
    if token:
        fig.update_layout(mapbox_accesstoken=token)
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0))
    return fig


def folium_available() -> bool:
    return has("folium")
