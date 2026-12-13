"""Command-line interface for SkyGuard AI."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from skyguard.anomaly_injector import inject_benchmark_anomalies
from skyguard.api import build_default_service, create_http_server
from skyguard.config import DEFAULT_TARGET_STATION
from skyguard.data_loader import (
    build_aligned_station_frame,
    download_meteostat_network,
    load_aws_network,
)
from skyguard.detector import SkyGuardDetector
from skyguard.pipeline import run_full_pipeline
from skyguard.streaming import RealTimeStreamEngine


def _cmd_prepare_data(root: Path, refresh: bool) -> None:
    dataset_dir = root / "dataset"
    raw_csv = dataset_dir / "raw" / "aws_network_2025_hourly.csv"
    if refresh or not raw_csv.exists():
        download_meteostat_network(dataset_dir)
    network_df, meta_df = load_aws_network(dataset_dir)
    clean_df = build_aligned_station_frame(network_df, meta_df, target_station=DEFAULT_TARGET_STATION)
    processed_dir = dataset_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(processed_dir / "aws_target_clean_2025.csv", index=False)
    bench_df, summary = inject_benchmark_anomalies(clean_df, seed=42)
    bench_df.to_csv(processed_dir / "aws_anomaly_benchmark_2025.csv", index=False)
    print(f"Prepared clean ({len(clean_df)} rows) and benchmark ({summary.total_rows} rows) datasets.")


def _cmd_run(root: Path) -> None:
    report = run_full_pipeline(root)
    print("\n=== SkyGuard AI Evaluation Summary ===")
    for k, v in report.metrics.items():
        print(f"  {k}: {v}")
    print("\n=== Imputation RMSE (Anomalous Hours) ===")
    for k, v in report.imputation_rmse.items():
        print(f"  {k}: {v}")
    print("\n=== Real-Time Streaming Telemetry ===")
    print(f"  Processed: {report.stream_stats.total_processed} obs | Alerts: {report.stream_stats.total_alerts}")
    print(f"  Mean latency: {report.stream_stats.mean_latency_ms} ms | P95: {report.stream_stats.p95_latency_ms} ms")
    print("\n=== ESP32 Edge AI Footprint ===")
    print(f"  Nodes: {report.edge_report.node_count} | Depth: {report.edge_report.tree_depth}")
    print(f"  Flash: ~{report.edge_report.estimated_flash_bytes} B | RAM: ~{report.edge_report.estimated_ram_bytes} B | Edge F1: {report.edge_report.edge_binary_f1}")
    print(f"\nDashboard written to: {report.dashboard_html}")
    print(f"Report JSON written to: {report.report_json}")


def _cmd_stream_demo(root: Path) -> None:
    clean_df = pd.read_csv(root / "dataset" / "processed" / "aws_target_clean_2025.csv")
    detector = SkyGuardDetector().fit(clean_df.iloc[:4380])
    engine = RealTimeStreamEngine(detector, window_hours=72)
    engine.warm_up(clean_df.iloc[4430:4502])

    # Inject the exact prompt example: 55 C, high humidity, abnormal pressure while neighbors are normal
    base_row = clean_df.iloc[4502].to_dict()
    normal_res, normal_ms = engine.process_observation(base_row)
    print(f"[Normal Reading] T={normal_res.temp}C P={normal_res.pres}hPa RH={normal_res.rhum}% -> "
          f"anomaly={normal_res.is_anomaly} cause={normal_res.root_cause.value} ({normal_ms} ms)")

    fault_row = dict(base_row)
    fault_row["time"] = "2025-07-07 15:00:00+00:00"
    fault_row["temp"] = 55.0
    fault_row["rhum"] = 96.0
    fault_row["pres"] = float(base_row["pres"]) - 18.5
    fault_res, fault_ms = engine.process_observation(fault_row)
    print(f"[Faulty Reading] T={fault_res.temp}C P={fault_res.pres}hPa RH={fault_res.rhum}% -> "
          f"anomaly={fault_res.is_anomaly} severity={fault_res.severity.value} "
          f"cause={fault_res.root_cause.value} conf={fault_res.confidence} ({fault_ms} ms)")
    print(f"  Reason: {fault_res.reason}")
    print(f"  SHAP:   {fault_res.shap_explanation}")
    print(f"  Imputed Corrected Estimate: T={fault_res.imputed_temp}C, P={fault_res.imputed_pres}hPa, RH={fault_res.imputed_rhum}%")


def _cmd_serve(root: Path, host: str, port: int) -> None:
    service = build_default_service(root)
    server = create_http_server(service, host=host, port=port)
    print(f"SkyGuard AI API & Operator Console listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SkyGuard AI server.")
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="SkyGuard AI CLI")
    parser.add_argument(
        "command",
        choices=["prepare-data", "run", "stream-demo", "serve"],
        help="Action to execute",
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2], help="Project root path")
    parser.add_argument("--refresh", action="store_true", help="Re-download raw Meteostat dataset")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host for serve")
    parser.add_argument("--port", type=int, default=8000, help="HTTP bind port for serve")
    args = parser.parse_args()

    if args.command == "prepare-data":
        _cmd_prepare_data(args.root, refresh=args.refresh)
    elif args.command == "run":
        _cmd_run(args.root)
    elif args.command == "stream-demo":
        _cmd_stream_demo(args.root)
    elif args.command == "serve":
        _cmd_serve(args.root, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
