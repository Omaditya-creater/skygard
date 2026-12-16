"""Interactive Plotly HTML visualization dashboard for SkyGuard AI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from skyguard.config import RootCause
from skyguard.detector import SensorHealthReport, SkyGuardDetector
from skyguard.features import FEATURE_COLUMNS, FEATURE_DISPLAY_NAMES, extract_features
from skyguard.preprocessing import parse_utc_timestamps

CAUSE_COLORS: dict[str, str] = {
    RootCause.SENSOR_SPIKE.value: "#ef4444",
    RootCause.FROZEN_SENSOR.value: "#f97316",
    RootCause.CALIBRATION_DRIFT.value: "#eab308",
    RootCause.COMMUNICATION_ERROR.value: "#a855f7",
    RootCause.MULTIVARIATE_FAULT.value: "#ec4899",
    RootCause.GENUINE_WEATHER_EVENT.value: "#10b981",
}


def build_dashboard(
    predictions_df: pd.DataFrame,
    health_report: SensorHealthReport,
    detector: SkyGuardDetector,
    metrics: dict[str, float],
    output_html: Path,
) -> Path:
    """Create a multi-panel interactive HTML dashboard and save it to ``output_html``."""
    df = predictions_df.copy()
    df["time"] = parse_utc_timestamps(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    # Compute global SHAP importance over flagged anomalies (capped at 150 rows for speed)
    anom_rows = df[df["is_anomaly_pred"]]
    shap_bar_labels: list[str] = []
    shap_bar_vals: list[float] = []
    if len(anom_rows) > 0 and detector.explainer is not None:
        lstm_recon = detector.lstm_ae.score(df) if detector.lstm_ae.is_fitted else None
        feats = extract_features(
            df,
            detector.bounds,
            detector.config,
            lstm_recon=lstm_recon,
            spatial_offsets=detector._spatial_baseline_offset,
        )
        sample_idx = anom_rows.index[:150]
        shap_mat = detector.explainer.explain_batch(feats.loc[sample_idx])
        mean_abs = np.abs(shap_mat).mean(axis=0)
        top_order = np.argsort(mean_abs)[::-1][:12]
        shap_bar_labels = [FEATURE_DISPLAY_NAMES.get(FEATURE_COLUMNS[i], FEATURE_COLUMNS[i]) for i in top_order][::-1]
        shap_bar_vals = [round(float(mean_abs[i]), 4) for i in top_order][::-1]

    fig = make_subplots(
        rows=5,
        cols=2,
        specs=[
            [{"colspan": 2}, None],
            [{"colspan": 2}, None],
            [{"colspan": 2}, None],
            [{"type": "bar"}, {"type": "bar"}],
            [{"type": "table", "colspan": 2}, None],
        ],
        vertical_spacing=0.06,
        horizontal_spacing=0.10,
        row_heights=[0.20, 0.18, 0.20, 0.22, 0.20],
        subplot_titles=(
            "Temperature (deg C) - Observations, Self-Healing Imputation & Detected Faults",
            "Atmospheric Pressure (hPa) - Temporal & Spatial Consistency",
            "Relative Humidity (%) & Isolation Forest / LSTM Autoencoder Anomaly Scores",
            "Sensor Health Status (%)",
            "Explainable AI: Top Mean |SHAP| Anomaly Drivers",
            "SkyGuard AI Alerts Log (Severity, Confidence, Root Cause & Corrected Estimate)",
        ),
    )

    # Row 1: Temperature
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["temp"],
            mode="lines",
            name="Observed Temp (C)",
            line={"color": "#38bdf8", "width": 1.4},
        ),
        row=1,
        col=1,
    )
    if "imputed_temp" in df.columns:
        imputed_plot = df["imputed_temp"].where(df["is_anomaly_pred"])
        fig.add_trace(
            go.Scatter(
                x=df["time"],
                y=imputed_plot,
                mode="markers+lines",
                name="Imputed Temp (C)",
                line={"color": "#22c55e", "width": 1.5, "dash": "dot"},
                marker={"size": 5, "color": "#22c55e"},
            ),
            row=1,
            col=1,
        )

    # Overlay anomaly markers by root cause on Temperature panel
    for cause, color in CAUSE_COLORS.items():
        sub = df[df["root_cause_pred"] == cause]
        if len(sub) == 0:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["time"],
                y=sub["temp"].fillna(sub["imputed_temp"]),
                mode="markers",
                name=cause,
                marker={
                    "size": 8 if cause != RootCause.GENUINE_WEATHER_EVENT.value else 7,
                    "color": color,
                    "symbol": "diamond" if cause == RootCause.GENUINE_WEATHER_EVENT.value else "circle",
                },
                text=sub["reason"],
                hovertemplate="%{x}<br>Temp: %{y:.1f} C<br>%{text}<extra>" + cause + "</extra>",
            ),
            row=1,
            col=1,
        )

    # Row 2: Pressure
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["pres"],
            mode="lines",
            name="Observed Pressure (hPa)",
            line={"color": "#818cf8", "width": 1.4},
        ),
        row=2,
        col=1,
    )
    if "nbr_pres_median" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["time"],
                y=df["nbr_pres_median"],
                mode="lines",
                name="Neighbor Consensus Pressure (hPa)",
                line={"color": "#94a3b8", "width": 1.0, "dash": "dash"},
            ),
            row=2,
            col=1,
        )

    # Row 3: Humidity & Anomaly Score
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["rhum"],
            mode="lines",
            name="Observed RH (%)",
            line={"color": "#2dd4bf", "width": 1.4},
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["anomaly_score"] * 100.0,
            mode="lines",
            name="Hybrid Anomaly Score (x100)",
            line={"color": "#f43f5e", "width": 1.2},
            opacity=0.75,
        ),
        row=3,
        col=1,
    )
    if "lstm_score" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["time"],
                y=df["lstm_score"] * 100.0,
                mode="lines",
                name="LSTM Autoencoder Score (x100)",
                line={"color": "#f59e0b", "width": 1.0, "dash": "dot"},
                opacity=0.70,
            ),
            row=3,
            col=1,
        )
    if "iso_score" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["time"],
                y=df["iso_score"] * 100.0,
                mode="lines",
                name="Isolation Forest Score (x100)",
                line={"color": "#a855f7", "width": 1.0, "dash": "dash"},
                opacity=0.60,
            ),
            row=3,
            col=1,
        )

    # Row 4 Col 1: Sensor Health Bars
    params = list(health_report.parameter_scores.keys())
    scores = [health_report.parameter_scores[p] for p in params]
    bar_colors = [
        "#22c55e" if s >= 85 else "#eab308" if s >= 65 else "#ef4444"
        for s in scores
    ]
    fig.add_trace(
        go.Bar(
            x=[p.upper() for p in params] + ["OVERALL"],
            y=scores + [health_report.overall_score],
            marker_color=bar_colors + ["#38bdf8"],
            name="Health Score",
            text=[f"{v:.1f}%" for v in scores + [health_report.overall_score]],
            textposition="auto",
        ),
        row=4,
        col=1,
    )

    # Row 4 Col 2: SHAP Importance Bars
    if shap_bar_labels:
        fig.add_trace(
            go.Bar(
                x=shap_bar_vals,
                y=shap_bar_labels,
                orientation="h",
                marker_color="#f59e0b",
                name="Mean |SHAP|",
            ),
            row=4,
            col=2,
        )

    # Row 5: Alerts Table (prioritize CRITICAL/HIGH alerts)
    alert_sample = anom_rows.sort_values(["anomaly_score", "confidence"], ascending=False).head(25)
    if len(alert_sample) > 0:
        obs_str = [
            f"{r['temp'] if pd.notna(r['temp']) else 'NaN'}C / {r['pres'] if pd.notna(r['pres']) else 'NaN'}hPa / {r['rhum'] if pd.notna(r['rhum']) else 'NaN'}%"
            for _, r in alert_sample.iterrows()
        ]
        imp_str = [
            f"{r['imputed_temp']:.1f}C / {r['imputed_pres']:.1f}hPa / {r['imputed_rhum']:.1f}%"
            for _, r in alert_sample.iterrows()
        ]
        fig.add_trace(
            go.Table(
                header={
                    "values": ["Time (UTC)", "Severity", "Confidence", "Root Cause", "Observed", "Imputed", "SHAP / Diagnostic"],
                    "fill_color": "#1e293b",
                    "font": {"color": "#f8fafc", "size": 11},
                    "align": "left",
                },
                cells={
                    "values": [
                        alert_sample["time"].dt.strftime("%Y-%m-%d %H:%M").tolist(),
                        alert_sample["severity"].tolist(),
                        [f"{c:.2f}" for c in alert_sample["confidence"]],
                        alert_sample["root_cause_pred"].tolist(),
                        obs_str,
                        imp_str,
                        [
                            s if s else r
                            for s, r in zip(alert_sample["shap_explanation"], alert_sample["reason"])
                        ],
                    ],
                    "fill_color": "#0f172a",
                    "font": {"color": "#e2e8f0", "size": 10},
                    "align": "left",
                },
            ),
            row=5,
            col=1,
        )

    kpi_subtitle = (
        f"Station {health_report.station} ({health_report.overall_status.value}: {health_report.overall_score}%) | "
        f"Hybrid iForest+GBDT+RF+LSTM-AE | "
        f"P: {metrics.get('precision', 0.0):.3f} | R: {metrics.get('recall', 0.0):.3f} | "
        f"F1: {metrics.get('f1', 0.0):.3f} | PR-AUC: {metrics.get('pr_auc', 0.0):.3f} | "
        f"MCC: {metrics.get('mcc', 0.0):.3f} | Weather FA: {int(metrics.get('weather_false_alarms', 0))}"
    )

    fig.update_layout(
        title={
            "text": f"<b>SkyGuard AI: Real-Time AWS Anomaly Detection & Self-Healing Dashboard</b><br><sup>{kpi_subtitle}</sup>",
            "x": 0.5,
        },
        template="plotly_dark",
        height=1720,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.015, "xanchor": "center", "x": 0.5},
        margin={"t": 120, "l": 70, "r": 40, "b": 40},
    )
    fig.update_yaxes(range=[0, 108], row=4, col=1)

    output_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_html), include_plotlyjs="cdn")
    return output_html
