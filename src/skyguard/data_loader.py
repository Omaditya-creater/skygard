"""Download and load multi-station hourly AWS data (temp, pres, rhum) from Meteostat."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from skyguard.config import CORE_PARAMETERS, DEFAULT_STATION_IDS
from skyguard.preprocessing import parse_utc_timestamps


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two coordinates."""
    r_km = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return float(2.0 * r_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def download_meteostat_network(
    output_dir: Path,
    station_ids: tuple[str, ...] = DEFAULT_STATION_IDS,
    start: datetime = datetime(2025, 1, 1, 0, 0),
    end: datetime = datetime(2025, 12, 31, 23, 0),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch real hourly temp, pres, and rhum observations for a regional station cluster.

    Saves individual station CSVs, combined ``aws_network_2025_hourly.csv``, and
    ``stations_metadata.csv`` into ``output_dir/raw``.
    """
    import meteostat as ms

    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    stations_df = ms.stations()
    available_ids = [sid for sid in station_ids if sid in stations_df.index]
    if not available_ids:
        raise ValueError(f"None of station IDs {station_ids} found in Meteostat index.")

    meta = stations_df.loc[available_ids, ["name", "country", "latitude", "longitude", "elevation"]].copy()
    meta.index.name = "station_id"
    target_lat = float(meta.iloc[0]["latitude"])
    target_lon = float(meta.iloc[0]["longitude"])
    meta["distance_from_target_km"] = [
        round(haversine_km(target_lat, target_lon, float(row["latitude"]), float(row["longitude"])), 2)
        for _, row in meta.iterrows()
    ]
    meta.reset_index().to_csv(output_dir / "stations_metadata.csv", index=False)

    ts = ms.hourly(
        available_ids,
        start,
        end,
        parameters=[ms.Parameter.TEMP, ms.Parameter.PRES, ms.Parameter.RHUM],
    )
    fetched = ts.fetch()
    if fetched is None:
        raise RuntimeError("Meteostat returned no observations for the requested stations and date range.")
    df = fetched.reset_index()

    # Normalize column names across meteostat versions
    rename_map = {}
    if "time" not in df.columns and "date" in df.columns:
        rename_map["date"] = "time"
    if "station" not in df.columns and "station_id" in df.columns:
        rename_map["station_id"] = "station"
    if rename_map:
        df = df.rename(columns=rename_map)

    df["time"] = parse_utc_timestamps(df["time"])
    keep_cols = ["station", "time", *CORE_PARAMETERS]
    df = df[keep_cols].sort_values(["station", "time"]).reset_index(drop=True)

    # Save individual station files and combined network file
    for sid, grp in df.groupby("station"):
        grp.to_csv(raw_dir / f"station_{sid}_2025.csv", index=False)
    df.to_csv(raw_dir / "aws_network_2025_hourly.csv", index=False)

    return df, meta.reset_index()


def load_aws_network(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the downloaded multi-station AWS dataset and metadata from disk."""
    raw_csv = dataset_dir / "raw" / "aws_network_2025_hourly.csv"
    meta_csv = dataset_dir / "stations_metadata.csv"
    if not raw_csv.exists() or not meta_csv.exists():
        raise FileNotFoundError(
            f"Dataset files not found in {dataset_dir}. Run download_meteostat_network first."
        )
    df = pd.read_csv(raw_csv, parse_dates=["time"])
    df["station"] = df["station"].astype(str)
    meta = pd.read_csv(meta_csv)
    meta["station_id"] = meta["station_id"].astype(str)
    return df, meta


def _weighted_row_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute outlier-resistant weighted median across peer stations per timestamp."""
    out = np.full(values.shape[0], np.nan, dtype=float)
    for i in range(values.shape[0]):
        row = values[i]
        mask = ~np.isnan(row)
        if not mask.any():
            continue
        vals = row[mask]
        wts = weights[mask]
        if vals.size == 1 or np.all(wts <= 0.0):
            out[i] = float(np.median(vals))
            continue
        order = np.argsort(vals)
        vals_s = vals[order]
        wts_s = wts[order]
        cum_w = np.cumsum(wts_s)
        cutoff = 0.5 * cum_w[-1]
        pos = int(np.searchsorted(cum_w, cutoff, side="left"))
        out[i] = float(vals_s[min(pos, len(vals_s) - 1)])
    return out


def build_aligned_station_frame(
    network_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    target_station: str = "10637",
) -> pd.DataFrame:
    """Align target station with inverse-distance-weighted spatial neighbor consensus.

    Uses station distance metadata (``1 / max(d_km, 5.0)``) to compute an outlier-resistant
    weighted median consensus alongside neighbor dispersion and pre-interpolation peer counts.
    """
    df = network_df.copy()
    df["station"] = df["station"].astype(str)
    df["time"] = parse_utc_timestamps(df["time"])
    df = df.drop_duplicates(subset=["station", "time"], keep="first").sort_values(["station", "time"])

    target = df[df["station"] == target_station].set_index("time").sort_index()
    full_idx = pd.date_range(target.index.min(), target.index.max(), freq="1h", tz="UTC")
    target = target.reindex(full_idx)
    target["station"] = target_station
    target.index.name = "time"

    dist_lookup: dict[str, float] = {}
    if not meta_df.empty and {"station_id", "distance_from_target_km"}.issubset(meta_df.columns):
        for _, mrow in meta_df.iterrows():
            dist_lookup[str(mrow["station_id"])] = float(mrow["distance_from_target_km"])
    elif not meta_df.empty and {"station_id", "latitude", "longitude"}.issubset(meta_df.columns):
        tmeta = meta_df[meta_df["station_id"].astype(str) == target_station]
        if not tmeta.empty:
            tlat, tlon = float(tmeta.iloc[0]["latitude"]), float(tmeta.iloc[0]["longitude"])
            for _, mrow in meta_df.iterrows():
                dist_lookup[str(mrow["station_id"])] = haversine_km(
                    tlat, tlon, float(mrow["latitude"]), float(mrow["longitude"])
                )

    neighbors = df[df["station"] != target_station].copy()
    pivots = {
        param: neighbors.pivot(index="time", columns="station", values=param).reindex(full_idx)
        for param in CORE_PARAMETERS
    }

    out = target[["station", *CORE_PARAMETERS]].copy()
    for param, piv in pivots.items():
        # Interpolate minor gaps (<3h) in neighbors for reliable consensus reference
        piv_clean = piv.interpolate(method="linear", limit=3)
        weights = np.array(
            [1.0 / max(5.0, dist_lookup.get(str(sid), 25.0)) for sid in piv_clean.columns],
            dtype=float,
        )
        out[f"nbr_{param}_median"] = _weighted_row_median(piv_clean.to_numpy(dtype=float), weights)
        out[f"nbr_{param}_std"] = piv_clean.std(axis=1).fillna(0.5)
        out[f"nbr_{param}_count"] = piv.notna().sum(axis=1)

    return out.reset_index()
