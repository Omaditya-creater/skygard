"""End-to-end training, evaluation, streaming, ESP32 edge export, and dashboard pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from skyguard.anomaly_injector import inject_benchmark_anomalies
from skyguard.config import DEFAULT_TARGET_STATION, MODEL_VERSION, RuntimeConfig
from skyguard.dashboard import build_dashboard
from skyguard.data_loader import build_aligned_station_frame, load_aws_network
from skyguard.detector import SensorHealthReport, SkyGuardDetector
from skyguard.edge_export import EdgeExportReport, export_esp32_edge_model
from skyguard.evaluation import evaluate_predictions
from skyguard.features import FEATURE_COLUMNS
from skyguard.storage import SkyGuardRepository
from skyguard.streaming import RealTimeStreamEngine, StreamStats


@dataclass(frozen=True)
class PipelineReport:
    """Complete evaluation and artifact report for SkyGuard AI."""

    metrics: dict[str, float]
    imputation_rmse: dict[str, float]
    stream_stats: StreamStats
    health_report: SensorHealthReport
    edge_report: EdgeExportReport
    predictions_csv: Path
    dashboard_html: Path
    report_json: Path


def run_full_pipeline(
    project_root: Path,
    station_id: str = DEFAULT_TARGET_STATION,
    split_ratio: float = 0.50,
    stream_sample_hours: int = 240,
) -> PipelineReport:
    """Execute the full SkyGuard AI workflow using strict temporal train/test separation."""
    dataset_dir = project_root / "dataset"
    processed_dir = dataset_dir / "processed"
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    clean_path = processed_dir / "aws_target_clean_2025.csv"
    bench_path = processed_dir / "aws_anomaly_benchmark_2025.csv"

    if clean_path.exists() and bench_path.exists():
        clean_df = pd.read_csv(clean_path)
        bench_df = pd.read_csv(bench_path)
    else:
        network_df, meta_df = load_aws_network(dataset_dir)
        clean_df = build_aligned_station_frame(network_df, meta_df, target_station=station_id)
        bench_df, _ = inject_benchmark_anomalies(clean_df, seed=42)

    split_idx = int(len(clean_df) * split_ratio)
    train_clean = clean_df.iloc[:split_idx].reset_index(drop=True)
    test_bench = bench_df.iloc[split_idx:].reset_index(drop=True)

    # 1. Fit hybrid detector strictly on clean Jan-Jun observations
    detector = SkyGuardDetector().fit(train_clean)

    # 2. Evaluate on unseen Jul-Dec anomaly-injected benchmark (PRD section 9 / TAD section 10)
    pred_df = detector.predict_dataframe(test_bench, compute_shap=True)
    eval_sum = evaluate_predictions(test_bench, pred_df, bounds=detector.bounds)

    y_true = test_bench["is_anomaly"].astype(int).to_numpy()
    anom_mask = y_true == 1
    root_cause_acc = (
        float(
            accuracy_score(
                test_bench.loc[anom_mask, "true_root_cause"],
                pred_df.loc[anom_mask, "root_cause_pred"],
            )
        )
        if anom_mask.any()
        else 1.0
    )

    metrics = {
        "precision": eval_sum.precision,
        "recall": eval_sum.recall,
        "f1": eval_sum.f1,
        "roc_auc": eval_sum.roc_auc,
        "pr_auc": eval_sum.pr_auc,
        "mcc": eval_sum.mcc,
        "f05": eval_sum.f05,
        "f2": eval_sum.f2,
        "prc_random_baseline": eval_sum.prc_random_baseline,
        "pr_auc_lift": eval_sum.pr_auc_lift,
        "event_recall": eval_sum.event_recall,
        "event_precision": eval_sum.event_precision,
        "event_f1": eval_sum.event_f1,
        "oneliner_f1": eval_sum.oneliner_f1,
        "false_positive_rate_clean": eval_sum.false_positive_rate_clean,
        "mean_detection_delay_hours": eval_sum.mean_detection_delay_hours,
        "root_cause_accuracy_on_anomalies": round(root_cause_acc, 4),
        "weather_false_alarms": float(eval_sum.weather_false_alarms),
        "weather_event_hours": float(eval_sum.weather_event_hours),
        "test_rows": float(len(test_bench)),
        "true_anomaly_rows": float(int(y_true.sum())),
    }

    # 3. Evaluate self-healing imputation RMSE on detected AND all true anomalous rows
    imputation_rmse: dict[str, float] = {}
    imputation_rmse_all_true: dict[str, float] = {}
    det_anom = pred_df["is_anomaly_pred"].to_numpy()
    for col in ("temp", "pres", "rhum"):
        clean_col = f"clean_{col}"
        if det_anom.any() and clean_col in test_bench.columns:
            err = pred_df.loc[det_anom, f"imputed_{col}"] - test_bench.loc[det_anom, clean_col]
            imputation_rmse[col] = round(float(np.sqrt(np.mean(err**2))), 3)
        else:
            imputation_rmse[col] = 0.0
        if anom_mask.any() and clean_col in test_bench.columns:
            err_all = pred_df.loc[anom_mask, f"imputed_{col}"] - test_bench.loc[anom_mask, clean_col]
            imputation_rmse_all_true[col] = round(float(np.sqrt(np.mean(err_all**2))), 3)
        else:
            imputation_rmse_all_true[col] = 0.0

    # 4. Real-time streaming simulation around the prompt 55 C spike episode
    prompt_matches = test_bench.index[test_bench["episode_id"].str.contains("PROMPT", na=False)].tolist()
    if prompt_matches:
        center = prompt_matches[0]
        start_s = max(72, center - stream_sample_hours // 2)
        end_s = min(len(test_bench), start_s + stream_sample_hours)
    else:
        start_s = 72
        end_s = min(len(test_bench), start_s + stream_sample_hours)

    engine = RealTimeStreamEngine(detector, window_hours=72)
    engine.warm_up(test_bench.iloc[max(0, start_s - 72) : start_s])
    _, stream_stats = engine.stream_dataframe(test_bench.iloc[start_s:end_s], compute_shap_on_alert=True)

    # 5. Sensor health report on recent 168-hour window & full test window
    health_report = detector.assess_sensor_health(pred_df, station_id=station_id, window_hours=168)

    # 6. Export Edge AI model for ESP32
    edge_report = export_esp32_edge_model(
        train_clean,
        output_header_path=outputs_dir / "esp32" / "skyguard_esp32_model.h",
        sketch_path=project_root / "firmware" / "esp32_skyguard" / "esp32_skyguard.ino",
    )

    # 7. Persist trained detector cache, immutable raw observations, alerts, and model registry
    detector.save_model_cache(outputs_dir / "skyguard_model.joblib")
    runtime_cfg = RuntimeConfig.from_env(project_root)
    repo = SkyGuardRepository(runtime_cfg.db_path)
    repo.save_raw_observations(test_bench, source_name="aws_anomaly_benchmark_2025.csv")
    repo.save_detection_results(pred_df, model_version=MODEL_VERSION)

    # 8. Save predictions CSV, alerts export CSV, Plotly HTML dashboard, and JSON summary
    predictions_csv = outputs_dir / "skyguard_predictions_2025_h2.csv"
    pred_df.to_csv(predictions_csv, index=False)

    alerts_csv = outputs_dir / "alerts_export.csv"
    alerts_csv.write_text(repo.export_alerts_csv(), encoding="utf-8")

    dashboard_html = build_dashboard(
        predictions_df=pred_df,
        health_report=health_report,
        detector=detector,
        metrics=metrics,
        output_html=outputs_dir / "skyguard_dashboard.html",
    )

    report_json = outputs_dir / "evaluation_report.json"
    summary_payload = {
        "model_version": MODEL_VERSION,
        "metrics": metrics,
        "confusion_matrix": eval_sum.confusion,
        "per_category_metrics": eval_sum.per_category_metrics,
        "baseline_comparison": eval_sum.baseline_comparison,
        "imputation_rmse": imputation_rmse,
        "imputation_rmse_all_true": imputation_rmse_all_true,
        "model_diagnostics": detector.get_model_diagnostics(),
        "lstm_autoencoder": {
            "seq_len": detector.lstm_ae.seq_len,
            "hidden_dim": detector.lstm_ae.hidden_dim,
            "latent_dim": detector.lstm_ae.latent_dim,
            "use_attention": detector.lstm_ae.use_attention,
            "reverse_decode": detector.lstm_ae.reverse_decode,
            "max_epochs": detector.lstm_ae.epochs,
            "epochs_ran": len(detector.lstm_ae.loss_history),
            "best_epoch": detector.lstm_ae.best_epoch,
            "best_val_loss": detector.lstm_ae.best_val_loss,
            "stopped_early": detector.lstm_ae.stopped_early,
            "loss_history": detector.lstm_ae.loss_history,
            "val_loss_history": detector.lstm_ae.val_loss_history,
            "lr_history": detector.lstm_ae.lr_history,
        },
        "stream_stats": {
            "total_processed": stream_stats.total_processed,
            "total_alerts": stream_stats.total_alerts,
            "mean_latency_ms": stream_stats.mean_latency_ms,
            "p95_latency_ms": stream_stats.p95_latency_ms,
            "max_latency_ms": stream_stats.max_latency_ms,
        },
        "health_report": {
            "station": health_report.station,
            "overall_status": health_report.overall_status.value,
            "overall_score": health_report.overall_score,
            "parameter_scores": health_report.parameter_scores,
            "drift_estimates": health_report.drift_estimates,
            "estimated_rul_hours": health_report.estimated_rul_hours or {},
            "min_rul_hours": health_report.min_rul_hours,
            "adaptive_sampling_mode": health_report.adaptive_sampling_mode,
            "maintenance_actions": list(health_report.maintenance_actions),
        },
        "edge_esp32": {
            "header_path": str(edge_report.header_path),
            "sketch_path": str(edge_report.sketch_path) if edge_report.sketch_path else None,
            "tree_depth": edge_report.tree_depth,
            "node_count": edge_report.node_count,
            "estimated_flash_bytes": edge_report.estimated_flash_bytes,
            "estimated_ram_bytes": edge_report.estimated_ram_bytes,
            "edge_binary_f1": edge_report.edge_binary_f1,
            "edge_pr_auc": edge_report.edge_pr_auc,
            "edge_mcc": edge_report.edge_mcc,
            "estimated_latency_us": edge_report.estimated_latency_us,
            "estimated_energy_uj": edge_report.estimated_energy_uj,
            "eval_split": edge_report.eval_split,
            "adaptive_tx_savings_pct": edge_report.adaptive_tx_savings_pct,
            "kf_glr_enabled": edge_report.kf_glr_enabled,
        },
    }
    report_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    repo.register_model(
        model_version=MODEL_VERSION,
        training_rows=len(train_clean),
        feature_schema=FEATURE_COLUMNS,
        metrics=summary_payload,
    )

    return PipelineReport(
        metrics=metrics,
        imputation_rmse=imputation_rmse,
        stream_stats=stream_stats,
        health_report=health_report,
        edge_report=edge_report,
        predictions_csv=predictions_csv,
        dashboard_html=dashboard_html,
        report_json=report_json,
    )
