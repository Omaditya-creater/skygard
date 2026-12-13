"""Prepare clean baseline and anomaly-injected benchmark datasets from Meteostat raw files."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from skyguard.anomaly_injector import inject_benchmark_anomalies
from skyguard.config import DEFAULT_TARGET_STATION
from skyguard.data_loader import (
    build_aligned_station_frame,
    download_meteostat_network,
    load_aws_network,
)


def main() -> None:
    dataset_dir = ROOT / "dataset"
    raw_csv = dataset_dir / "raw" / "aws_network_2025_hourly.csv"
    if not raw_csv.exists():
        print("Downloading Meteostat network dataset...")
        download_meteostat_network(dataset_dir)

    network_df, meta_df = load_aws_network(dataset_dir)
    clean_target = build_aligned_station_frame(
        network_df, meta_df, target_station=DEFAULT_TARGET_STATION
    )

    processed_dir = dataset_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    clean_path = processed_dir / "aws_target_clean_2025.csv"
    clean_target.to_csv(clean_path, index=False)

    benchmark_df, summary = inject_benchmark_anomalies(clean_target, seed=42)
    bench_path = processed_dir / "aws_anomaly_benchmark_2025.csv"
    benchmark_df.to_csv(bench_path, index=False)

    print(f"Saved clean target dataset: {clean_path} ({len(clean_target)} rows)")
    print(f"Saved anomaly benchmark dataset: {bench_path} ({summary.total_rows} rows)")
    print(f"Anomalous hours: {summary.anomalous_rows}, Genuine event hours: {summary.genuine_event_rows}")
    print("Root-cause distribution:", summary.counts_by_root_cause)


if __name__ == "__main__":
    main()
