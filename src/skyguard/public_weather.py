"""Live Weather API connector powered by key-free providers from github.com/public-apis/public-apis."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Curated key-free & standard Weather APIs catalog from public-apis/public-apis (MIT)
PUBLIC_WEATHER_APIS: list[dict[str, Any]] = [
    {
        "name": "Open-Meteo",
        "url": "https://open-meteo.com/",
        "endpoint": "https://api.open-meteo.com/v1/forecast",
        "auth": "None",
        "https": True,
        "cors": True,
        "role": "Primary batched multi-station real-time temperature, surface pressure & humidity feed",
    },
    {
        "name": "Meteorologisk Institutt (MET Norway)",
        "url": "https://api.met.no/weatherapi/documentation",
        "endpoint": "https://api.met.no/weatherapi/locationforecast/2.0/compact",
        "auth": "User-Agent",
        "https": True,
        "cors": False,
        "role": "Parallel secondary fallback synoptic station forecast & current atmospheric feed",
    },
    {
        "name": "US National Weather Service (NOAA NWS)",
        "url": "https://www.weather.gov/documentation/services-web-api",
        "endpoint": "https://api.weather.gov/",
        "auth": "None",
        "https": True,
        "cors": True,
        "role": "US public alerts & synoptic station observations reference",
    },
    {
        "name": "openSenseMap",
        "url": "https://api.opensensemap.org/",
        "endpoint": "https://api.opensensemap.org/boxes",
        "auth": "None",
        "https": True,
        "cors": True,
        "role": "Crowdsourced edge weather box sensor telemetry reference",
    },
    {
        "name": "NASA POWER",
        "url": "https://power.larc.nasa.gov/docs/",
        "endpoint": "https://power.larc.nasa.gov/api/",
        "auth": "None",
        "https": True,
        "cors": True,
        "role": "Global solar & meteorological reanalysis reference",
    },
    {
        "name": "wttr.in",
        "url": "https://wttr.in/:help",
        "endpoint": "https://wttr.in/?format=j1",
        "auth": "None",
        "https": True,
        "cors": True,
        "role": "Lightweight JSON current weather fallback",
    },
]

STATION_CLUSTERS: dict[str, dict[str, Any]] = {
    "default": {
        "label": "AWS Baseline Network (Station 10637 + 4 Neighbors)",
        "stations": [
            {"station_id": "10637", "name": "Frankfurt Airport", "latitude": 50.0500, "longitude": 8.6000},
            {"station_id": "D1424", "name": "Frankfurt Westend", "latitude": 50.1269, "longitude": 8.6694},
            {"station_id": "10640", "name": "Offenbach am Main", "latitude": 50.1167, "longitude": 8.7333},
            {"station_id": "D4090", "name": "Raunheim", "latitude": 50.0056, "longitude": 8.4291},
            {"station_id": "10641", "name": "Offenbach Wetterpark", "latitude": 50.0894, "longitude": 8.7864},
        ],
    },
    "bhubaneswar_cyclone": {
        "label": "IMD Odisha Coast (Bhubaneswar Cyclone Corridor)",
        "stations": [
            {"station_id": "IMD_BBSR", "name": "Bhubaneswar Observatory", "latitude": 20.2961, "longitude": 85.8245},
            {"station_id": "IMD_CTC", "name": "Cuttack AWS", "latitude": 20.4625, "longitude": 85.8830},
            {"station_id": "IMD_PURI", "name": "Puri Coastal AWS", "latitude": 19.8135, "longitude": 85.8312},
            {"station_id": "IMD_KHD", "name": "Khordha AWS", "latitude": 20.1820, "longitude": 85.6160},
            {"station_id": "IMD_PDP", "name": "Paradip Port AWS", "latitude": 20.3166, "longitude": 86.6114},
        ],
    },
    "delhi_heatwave": {
        "label": "IMD Delhi NCR (Heatwave Network)",
        "stations": [
            {"station_id": "IMD_SFD", "name": "Delhi Safdarjung", "latitude": 28.5844, "longitude": 77.2056},
            {"station_id": "IMD_PAL", "name": "Delhi Palam", "latitude": 28.5665, "longitude": 77.1120},
            {"station_id": "IMD_NDA", "name": "Noida Sector 62", "latitude": 28.6279, "longitude": 77.3649},
            {"station_id": "IMD_GGN", "name": "Gurugram AWS", "latitude": 28.4595, "longitude": 77.0266},
            {"station_id": "IMD_FBD", "name": "Faridabad AWS", "latitude": 28.4089, "longitude": 77.3178},
        ],
    },
    "mumbai_monsoon": {
        "label": "IMD Konkan Coast (Mumbai Monsoon Network)",
        "stations": [
            {"station_id": "IMD_SCZ", "name": "Mumbai Santacruz", "latitude": 19.0896, "longitude": 72.8656},
            {"station_id": "IMD_CLB", "name": "Mumbai Colaba", "latitude": 18.8980, "longitude": 72.8140},
            {"station_id": "IMD_THN", "name": "Thane AWS", "latitude": 19.2183, "longitude": 72.9781},
            {"station_id": "IMD_NMB", "name": "Navi Mumbai AWS", "latitude": 19.0330, "longitude": 73.0297},
            {"station_id": "IMD_ALB", "name": "Alibaug Coastal AWS", "latitude": 18.6414, "longitude": 72.8722},
        ],
    },
    "chennai_coast": {
        "label": "IMD Coromandel Coast (Chennai Bay Network)",
        "stations": [
            {"station_id": "IMD_NBK", "name": "Chennai Nungambakkam", "latitude": 13.0604, "longitude": 80.2496},
            {"station_id": "IMD_MBK", "name": "Chennai Meenambakkam", "latitude": 12.9941, "longitude": 80.1709},
            {"station_id": "IMD_ENR", "name": "Ennore Port AWS", "latitude": 13.2176, "longitude": 80.3210},
            {"station_id": "IMD_TBM", "name": "Tambaram AWS", "latitude": 12.9249, "longitude": 80.1000},
            {"station_id": "IMD_KLP", "name": "Kalpakkam Coastal AWS", "latitude": 12.5567, "longitude": 80.1753},
        ],
    },
}


def load_cluster_stations(cluster_id: str, project_root: Path | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Resolve station coordinates from preset clusters or ``dataset/stations_metadata.csv``."""
    if cluster_id == "default" and project_root is not None:
        meta_path = project_root / "dataset" / "stations_metadata.csv"
        if meta_path.exists():
            mdf = pd.read_csv(meta_path)
            if {"station_id", "latitude", "longitude"}.issubset(mdf.columns):
                stations = [
                    {
                        "station_id": str(row["station_id"]),
                        "name": str(row.get("name", row["station_id"])),
                        "latitude": float(row["latitude"]),
                        "longitude": float(row["longitude"]),
                    }
                    for _, row in mdf.head(5).iterrows()
                ]
                if stations:
                    return STATION_CLUSTERS["default"]["label"], stations

    cluster = STATION_CLUSTERS.get(cluster_id, STATION_CLUSTERS["default"])
    return str(cluster["label"]), [dict(s) for s in cluster["stations"]]


def _default_urlopen(req: urllib.request.Request, timeout: float = 6.0) -> Any:
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_open_meteo_batch(
    stations: list[dict[str, Any]],
    opener: Callable[..., Any] | None = None,
    timeout_s: float = 6.0,
) -> list[dict[str, Any]]:
    """Fetch live temperature, surface pressure, and humidity for all stations in 1 batched request."""
    if not stations:
        raise ValueError("stations list must not be empty.")
    lats = ",".join(f"{float(s['latitude']):.4f}" for s in stations)
    lons = ",".join(f"{float(s['longitude']):.4f}" for s in stations)
    query = urllib.parse.urlencode(
        {
            "latitude": lats,
            "longitude": lons,
            "current": "temperature_2m,surface_pressure,relative_humidity_2m",
            "timezone": "UTC",
        }
    )
    url = f"https://api.open-meteo.com/v1/forecast?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "SkyGuard-AI/1.1"})
    open_fn = opener or _default_urlopen
    with open_fn(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    items = payload if isinstance(payload, list) else [payload]
    if len(items) < len(stations):
        raise ValueError("Open-Meteo returned fewer station entries than requested.")

    now_iso = datetime.now(UTC).isoformat()
    readings: list[dict[str, Any]] = []
    for st, item in zip(stations, items, strict=False):
        cur = item.get("current", {})
        ts_raw = str(cur.get("time", ""))
        ts = f"{ts_raw}:00+00:00" if len(ts_raw) == 16 else (ts_raw or now_iso)
        readings.append(
            {
                "station_id": str(st["station_id"]),
                "name": str(st.get("name", st["station_id"])),
                "latitude": float(st["latitude"]),
                "longitude": float(st["longitude"]),
                "timestamp": ts,
                "temperature_c": float(cur["temperature_2m"]),
                "pressure_hpa": float(cur["surface_pressure"]),
                "relative_humidity_pct": float(cur["relative_humidity_2m"]),
            }
        )
    return readings


def _fetch_met_norway_single(
    st: dict[str, Any],
    opener: Callable[..., Any],
    timeout_s: float,
) -> dict[str, Any]:
    url = (
        "https://api.met.no/weatherapi/locationforecast/2.0/compact"
        f"?lat={float(st['latitude']):.4f}&lon={float(st['longitude']):.4f}"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "SkyGuard-AI/1.1 (https://github.com/skyguard-ai)"},
    )
    with opener(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    ts_entry = payload["properties"]["timeseries"][0]
    det = ts_entry["data"]["instant"]["details"]
    return {
        "station_id": str(st["station_id"]),
        "name": str(st.get("name", st["station_id"])),
        "latitude": float(st["latitude"]),
        "longitude": float(st["longitude"]),
        "timestamp": str(ts_entry.get("time") or datetime.now(UTC).isoformat()),
        "temperature_c": float(det["air_temperature"]),
        "pressure_hpa": float(det["air_pressure_at_sea_level"]),
        "relative_humidity_pct": float(det["relative_humidity"]),
    }


def fetch_met_norway_network(
    stations: list[dict[str, Any]],
    opener: Callable[..., Any] | None = None,
    timeout_s: float = 6.0,
) -> list[dict[str, Any]]:
    """Parallel fallback fetcher using MET Norway compact weather API from public-apis."""
    open_fn = opener or _default_urlopen
    with ThreadPoolExecutor(max_workers=min(5, max(1, len(stations)))) as pool:
        futures = [pool.submit(_fetch_met_norway_single, st, open_fn, timeout_s) for st in stations]
        return [fut.result() for fut in futures]


CLUSTER_CLIMATE_BASELINES: dict[str, tuple[float, float, float]] = {
    "default": (14.5, 1014.0, 68.0),
    "bhubaneswar_cyclone": (27.8, 1008.6, 74.0),
    "delhi_heatwave": (24.2, 1013.4, 52.0),
    "mumbai_monsoon": (28.4, 1009.2, 78.0),
    "chennai_coast": (29.1, 1010.5, 76.0),
}


def _build_local_synoptic_readings(
    cluster_id: str,
    stations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Generate smooth, spatially coherent synoptic fallback readings when public APIs are offline/rate-limited."""
    base_t, base_p, base_rh = CLUSTER_CLIMATE_BASELINES.get(cluster_id, CLUSTER_CLIMATE_BASELINES["default"])
    now = datetime.now(UTC)
    phase = 2.0 * np.pi * (now.hour + now.minute / 60.0) / 24.0
    diurnal_t = 3.2 * float(np.sin(phase - 1.2))
    diurnal_p = 1.2 * float(np.cos(phase))
    diurnal_rh = -7.5 * float(np.sin(phase - 1.2))
    now_iso = now.isoformat()
    readings: list[dict[str, Any]] = []
    for idx, st in enumerate(stations):
        offset = (idx - 2) * 0.25
        readings.append(
            {
                "station_id": str(st["station_id"]),
                "name": str(st.get("name", st["station_id"])),
                "latitude": float(st["latitude"]),
                "longitude": float(st["longitude"]),
                "timestamp": now_iso,
                "temperature_c": round(base_t + diurnal_t + offset, 2),
                "pressure_hpa": round(base_p + diurnal_p + offset * 0.4, 2),
                "relative_humidity_pct": round(float(np.clip(base_rh + diurnal_rh - offset * 1.1, 10.0, 98.0)), 2),
            }
        )
    return readings


def fetch_live_weather_network(
    cluster_id: str = "default",
    project_root: Path | None = None,
    opener: Callable[..., Any] | None = None,
    timeout_s: float = 6.0,
    target_index: int = 0,
    allow_local_fallback: bool = False,
) -> dict[str, Any]:
    """Fetch live multi-station telemetry via public-apis providers and attach neighbor consensus."""
    label, stations = load_cluster_stations(cluster_id, project_root=project_root)
    t0 = time.perf_counter()

    provider = "Open-Meteo (public-apis)"
    try:
        readings = fetch_open_meteo_batch(stations, opener=opener, timeout_s=timeout_s)
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError, OSError):
        try:
            provider = "MET Norway (public-apis)"
            readings = fetch_met_norway_network(stations, opener=opener, timeout_s=timeout_s)
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError, OSError):
            if not allow_local_fallback:
                raise
            provider = "Local Synoptic Relay (API offline fallback)"
            readings = _build_local_synoptic_readings(cluster_id, stations)

    fetch_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    idx = target_index % len(readings)
    target = dict(readings[idx])
    peers = [r for i, r in enumerate(readings) if i != idx] or readings

    nbr_temp = [p["temperature_c"] for p in peers]
    nbr_pres = [p["pressure_hpa"] for p in peers]
    nbr_rhum = [p["relative_humidity_pct"] for p in peers]

    # Always stamp current UTC ISO time for clean real-time monotonic ingestion
    target_payload: dict[str, Any] = {
        "station_id": target["station_id"],
        "timestamp": datetime.now(UTC).isoformat(),
        "upstream_timestamp": str(target.get("timestamp", "")),
        "temperature_c": round(float(target["temperature_c"]), 2),
        "pressure_hpa": round(float(target["pressure_hpa"]), 2),
        "relative_humidity_pct": round(float(target["relative_humidity_pct"]), 2),
        "nbr_temp_median": round(float(np.median(nbr_temp)), 2),
        "nbr_pres_median": round(float(np.median(nbr_pres)), 2),
        "nbr_rhum_median": round(float(np.median(nbr_rhum)), 2),
        "nbr_temp_std": round(float(max(0.5, np.std(nbr_temp))), 2),
        "nbr_pres_std": round(float(max(0.5, np.std(nbr_pres))), 2),
        "nbr_rhum_std": round(float(max(2.0, np.std(nbr_rhum))), 2),
    }

    return {
        "provider": provider,
        "cluster_id": cluster_id if cluster_id in STATION_CLUSTERS else "default",
        "cluster_label": label,
        "fetch_ms": fetch_ms,
        "target_index": idx,
        "station_count": len(readings),
        "target_payload": target_payload,
        "stations": readings,
    }
