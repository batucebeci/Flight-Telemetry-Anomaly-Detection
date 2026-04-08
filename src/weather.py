"""External weather context client (Open-Meteo by default)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from urllib import parse as url_parse
from urllib import request as url_request

import pandas as pd

from .logger import get_logger


log = get_logger(__name__)


class WeatherProvider(Protocol):
    def fetch_hourly(self, lat: float, lon: float,
                     start: datetime, end: datetime) -> pd.DataFrame: ...


@dataclass
class OpenMeteoProvider:
    base_url: str = "https://api.open-meteo.com/v1/forecast"
    timeout: float = 10.0

    def fetch_hourly(self, lat: float, lon: float,
                     start: datetime, end: datetime) -> pd.DataFrame:
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,wind_speed_10m,wind_direction_10m",
            "start_date": start.date().isoformat(),
            "end_date": end.date().isoformat(),
            "timezone": "UTC",
        }
        url = f"{self.base_url}?{url_parse.urlencode(params)}"
        try:
            with url_request.urlopen(url, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            log.warning("Weather fetch failed: %s", exc)
            return pd.DataFrame()
        hourly = payload.get("hourly", {})
        if not hourly:
            return pd.DataFrame()
        return pd.DataFrame({
            "timestamp": pd.to_datetime(hourly["time"], utc=True),
            "ambient_temperature": hourly.get("temperature_2m"),
            "observed_wind_speed": hourly.get("wind_speed_10m"),
            "observed_wind_direction": hourly.get("wind_direction_10m"),
        })


def merge_weather(
    df: pd.DataFrame,
    provider: WeatherProvider | None = None,
) -> pd.DataFrame:
    """Pull weather for each flight's home coords and merge by nearest hour."""
    if "latitude" not in df.columns or "longitude" not in df.columns:
        return df
    provider = provider or OpenMeteoProvider()
    enriched_pieces = []
    for flight_id, group in df.groupby("flight_id", sort=False):
        lat = float(group["latitude"].mean())
        lon = float(group["longitude"].mean())
        start = group["timestamp"].min().to_pydatetime()
        end = group["timestamp"].max().to_pydatetime()
        weather = provider.fetch_hourly(lat, lon, start, end)
        if weather.empty:
            enriched_pieces.append(group)
            continue
        group = group.sort_values("timestamp")
        weather = weather.sort_values("timestamp")
        merged = pd.merge_asof(
            group, weather, on="timestamp",
            direction="nearest", tolerance=pd.Timedelta(hours=1),
        )
        enriched_pieces.append(merged)
    return pd.concat(enriched_pieces, ignore_index=True)
