"""REST API service and lightweight HTTP server implementing SAD section 8 & TAD section 9."""

from __future__ import annotations

import io
import json
import logging
import math
import re
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd

from skyguard.config import MODEL_VERSION, RuntimeConfig
from skyguard.detector import SkyGuardDetector
from skyguard.disaster import assess_disaster_readiness, build_disaster_scenario
from skyguard.features import FEATURE_COLUMNS
from skyguard.ingestion import (
    SchemaValidationError,
    build_multi_station_frames,
    validate_and_prepare_dataframe,
    validate_observation_payload,
)
from skyguard.public_weather import (
    PUBLIC_WEATHER_APIS,
    STATION_CLUSTERS,
    fetch_live_weather_network,
)
from skyguard.storage import SkyGuardRepository
from skyguard.streaming import RealTimeStreamEngine
from skyguard.web_ui import OPERATOR_UI_HTML


class SkyGuardService:
    """Application controller coordinating validation, detection, storage, and alerts."""

    def __init__(
        self,
        detector: SkyGuardDetector,
        repository: SkyGuardRepository,
        config: RuntimeConfig | None = None,
        dashboard_html_path: Path | None = None,
        project_root: Path | None = None,
    ) -> None:
        self.detector = detector
        self.repository = repository
        self.config = config or RuntimeConfig()
        self.dashboard_html_path = dashboard_html_path
        self.project_root = project_root
        self._station_engines: dict[str, RealTimeStreamEngine] = {}
        self._station_locks: dict[str, threading.RLock] = {}
        self._engines_lock = threading.RLock()

    def _get_engine_with_lock(self, station_id: str) -> tuple[RealTimeStreamEngine, threading.RLock]:
        with self._engines_lock:
            if station_id not in self._station_engines:
                self._station_engines[station_id] = RealTimeStreamEngine(self.detector, window_hours=72)
                self._station_locks[station_id] = threading.RLock()
            return self._station_engines[station_id], self._station_locks[station_id]

    def _get_engine(self, station_id: str) -> RealTimeStreamEngine:
        return self._get_engine_with_lock(station_id)[0]

    def upload_csv_text(self, csv_text: str, source_name: str = "upload.csv") -> dict[str, Any]:
        """Validate, store raw observations immutably, run multi-station inference, and persist alerts."""
        if not csv_text or not csv_text.strip():
            raise SchemaValidationError("Uploaded CSV is empty.")
        raw_df = pd.read_csv(io.StringIO(csv_text))
        immutable_raw, valid_df, report = validate_and_prepare_dataframe(
            raw_df,
            source_name=source_name,
            expected_interval_minutes=self.config.expected_interval_minutes,
        )
        self.repository.save_raw_observations(immutable_raw, source_name=source_name)
        frames = build_multi_station_frames(valid_df)
        pred_frames = self.detector.predict_multi_station(frames, compute_shap=True)

        total_alerts = 0
        station_summaries: list[dict[str, Any]] = []
        root_cause_counts: dict[str, int] = {}
        series_by_station: dict[str, dict[str, list[Any]]] = {}
        uploaded_anomalies: list[dict[str, Any]] = []

        for sid, pframe in pred_frames.items():
            total_alerts += self.repository.save_detection_results(pframe, model_version=self.config.model_version)
            engine, st_lock = self._get_engine_with_lock(sid)
            with st_lock:
                engine.warm_up(pframe)

            anom_mask = pframe["is_anomaly_pred"].astype(bool)
            n_rows = len(pframe)
            n_anom = int(anom_mask.sum())
            station_summaries.append(
                {
                    "station_id": sid,
                    "row_count": n_rows,
                    "anomaly_count": n_anom,
                    "anomaly_rate_pct": round(100.0 * n_anom / max(n_rows, 1), 2),
                    "temp_min": round(float(pframe["temp"].min(skipna=True)), 2) if pframe["temp"].notna().any() else None,
                    "temp_max": round(float(pframe["temp"].max(skipna=True)), 2) if pframe["temp"].notna().any() else None,
                    "pres_min": round(float(pframe["pres"].min(skipna=True)), 2) if pframe["pres"].notna().any() else None,
                    "pres_max": round(float(pframe["pres"].max(skipna=True)), 2) if pframe["pres"].notna().any() else None,
                    "rhum_min": round(float(pframe["rhum"].min(skipna=True)), 2) if pframe["rhum"].notna().any() else None,
                    "rhum_max": round(float(pframe["rhum"].max(skipna=True)), 2) if pframe["rhum"].notna().any() else None,
                }
            )

            if n_anom > 0:
                for rc, cnt in pframe.loc[anom_mask, "root_cause_pred"].astype(str).value_counts().items():
                    root_cause_counts[str(rc)] = root_cause_counts.get(str(rc), 0) + int(cnt)

                remaining = max(0, 120 - len(uploaded_anomalies))
                if remaining > 0:
                    for _, r in pframe.loc[anom_mask].head(remaining).iterrows():
                        uploaded_anomalies.append(
                            {
                                "timestamp": pd.Timestamp(r["time"]).isoformat(),
                                "station_id": sid,
                                "severity": str(r["severity"]).lower(),
                                "root_cause": str(r["root_cause_pred"]),
                                "confidence": round(float(r["confidence"]), 3),
                                "temperature_c": None if pd.isna(r["temp"]) else round(float(r["temp"]), 2),
                                "pressure_hpa": None if pd.isna(r["pres"]) else round(float(r["pres"]), 2),
                                "relative_humidity_pct": None if pd.isna(r["rhum"]) else round(float(r["rhum"]), 2),
                                "imputed_temperature_c": round(float(r["imputed_temp"]), 2),
                                "imputed_pressure_hpa": round(float(r["imputed_pres"]), 2),
                                "imputed_relative_humidity_pct": round(float(r["imputed_rhum"]), 2),
                                "explanation": str(r["shap_explanation"] or r["reason"]),
                            }
                        )

            # Preserve all anomaly points and uniformly cap normal points at 720 for responsive plotting
            if n_rows > 720:
                step = max(1, n_rows // 720)
                keep_mask = anom_mask.to_numpy().copy()
                keep_mask[::step] = True
                plot_df = pframe.loc[keep_mask]
            else:
                plot_df = pframe

            series_by_station[sid] = {
                "timestamps": [pd.Timestamp(t).isoformat() for t in plot_df["time"]],
                "temp": [None if pd.isna(v) else round(float(v), 2) for v in plot_df["temp"]],
                "pres": [None if pd.isna(v) else round(float(v), 2) for v in plot_df["pres"]],
                "rhum": [None if pd.isna(v) else round(float(v), 2) for v in plot_df["rhum"]],
                "imputed_temp": [round(float(v), 2) for v in plot_df["imputed_temp"]],
                "imputed_pres": [round(float(v), 2) for v in plot_df["imputed_pres"]],
                "imputed_rhum": [round(float(v), 2) for v in plot_df["imputed_rhum"]],
                "is_anomaly": [bool(v) for v in plot_df["is_anomaly_pred"]],
                "anomaly_score": [round(float(v), 3) for v in plot_df["anomaly_score"]],
                "root_cause": [str(v) for v in plot_df["root_cause_pred"]],
                "severity": [str(v).lower() for v in plot_df["severity"]],
                "explanation": [str(a or b) for a, b in zip(plot_df["shap_explanation"], plot_df["reason"], strict=False)],
            }

        return {
            "source_name": report.source_name,
            "total_raw_rows": report.total_raw_rows,
            "valid_rows": report.valid_rows,
            "duplicate_rows": report.duplicate_rows,
            "time_gap_rows": report.time_gap_rows,
            "stations": list(report.stations),
            "alerts_generated": total_alerts,
            "model_version": self.config.model_version,
            "station_summaries": station_summaries,
            "root_cause_counts": root_cause_counts,
            "series_by_station": series_by_station,
            "anomalies": uploaded_anomalies,
        }

    def ingest_observation(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate one JSON observation, run real-time inference, and persist results."""
        norm = validate_observation_payload(payload)
        sid = str(norm["station"])
        raw_df = pd.DataFrame([norm])
        self.repository.save_raw_observations(raw_df, source_name="stream_api")

        engine, st_lock = self._get_engine_with_lock(sid)
        with st_lock:
            res, latency_ms = engine.process_observation(norm, compute_shap_on_alert=True)
        pres_roc_3h = float(payload.get("pres_roc_3h_hint", res.pres_roc_3h))
        disaster = assess_disaster_readiness(
            station_id=sid,
            temp_c=res.temp,
            pres_hpa=res.pres,
            rhum_pct=res.rhum,
            imputed_temp_c=res.imputed_temp,
            imputed_pres_hpa=res.imputed_pres,
            imputed_rhum_pct=res.imputed_rhum,
            is_anomaly=res.is_anomaly,
            root_cause=res.root_cause,
            confidence=res.confidence,
            pres_roc_3h=pres_roc_3h,
            temp_roc_1h=res.temp_roc_1h,
        )

        # Persist single-row result and alert
        row_pred = pd.DataFrame(
            [
                {
                    "time": norm["time"],
                    "station": sid,
                    "temp": norm["temp"],
                    "pres": norm["pres"],
                    "rhum": norm["rhum"],
                    "is_anomaly_pred": res.is_anomaly,
                    "anomaly_score": res.anomaly_score,
                    "confidence": res.confidence,
                    "severity": res.severity.value,
                    "probable_category": res.probable_category.value,
                    "root_cause_pred": res.root_cause.value,
                    "affected_parameters": list(res.affected_parameters),
                    "reason": res.reason,
                    "shap_explanation": res.shap_explanation,
                    "imputed_temp": res.imputed_temp,
                    "imputed_pres": res.imputed_pres,
                    "imputed_rhum": res.imputed_rhum,
                }
            ]
        )
        self.repository.save_detection_results(row_pred, model_version=res.model_version)

        return {
            "timestamp": pd.to_datetime(norm["time"], utc=True).isoformat(),
            "station_id": sid,
            "is_anomaly": res.is_anomaly,
            "anomaly_score": res.anomaly_score,
            "confidence_indicator": res.confidence,
            "severity": res.severity.value.lower(),
            "probable_category": res.probable_category.value,
            "root_cause": res.root_cause.value,
            "affected_parameters": list(res.affected_parameters),
            "explanation": res.shap_explanation or res.reason,
            "imputed_estimates": {
                "temperature_c": res.imputed_temp,
                "pressure_hpa": res.imputed_pres,
                "relative_humidity_pct": res.imputed_rhum,
            },
            "conformal_p_value": res.conformal_p_value,
            "imputed_uncertainty_ci95": {
                "temperature_c": res.imputed_temp_ci95,
                "pressure_hpa": res.imputed_pres_ci95,
                "relative_humidity_pct": res.imputed_rhum_ci95,
            },
            "kf_glr_score": res.kf_glr_score,
            "adaptive_sampling_mode": res.adaptive_sampling_mode,
            "model_version": res.model_version,
            "latency_ms": latency_ms,
            "disaster_assessment": {
                "imd_alert_color": disaster.imd_alert_color.value,
                "hazard_type": disaster.hazard_type.value,
                "assimilation_action": disaster.assimilation_action.value,
                "heat_index_c": disaster.heat_index_c,
                "wet_bulb_c": disaster.wet_bulb_c,
                "dew_point_c": disaster.dew_point_c,
                "heat_regime": disaster.heat_regime,
                "hi_uncertainty_c": disaster.hi_uncertainty_c,
                "nwp_obs_weight": disaster.nwp_obs_weight,
                "secondary_hazards": list(disaster.secondary_hazards),
                "trust_score": disaster.trust_score,
                "advisory_message": disaster.advisory_message,
            },
        }

    def simulate_disaster(self, scenario: str, station_id: str = "10637") -> dict[str, Any]:
        """Run a multi-station disaster vs sensor-fault simulation scenario."""
        payload = build_disaster_scenario(scenario=scenario, station_id=station_id)
        out = self.ingest_observation(payload)
        out["scenario"] = scenario
        return out

    def get_disaster_status(self, station_id: str = "10637") -> dict[str, Any]:
        """Summarize latest IMD disaster readiness & sensor quarantine metrics for a station."""
        recent = self.repository.query_observations(station_id=station_id, limit=24)
        alerts = self.repository.query_alerts(station_id=station_id, limit=500)
        quarantined_count = len(alerts)
        if not recent:
            return {
                "station_id": station_id,
                "imd_alert_color": "green",
                "hazard_type": "NONE",
                "assimilation_action": "TRUST_RAW",
                "quarantined_faults": 0,
                "advisory_message": "No observations recorded yet.",
            }
        latest = recent[-1]
        pres_roc_3h = (
            float(latest["pressure_hpa"]) - float(recent[-4]["pressure_hpa"])
            if len(recent) >= 4
            and latest.get("pressure_hpa") is not None
            and recent[-4].get("pressure_hpa") is not None
            else 0.0
        )
        assessment = assess_disaster_readiness(
            station_id=station_id,
            temp_c=latest.get("temperature_c"),
            pres_hpa=latest.get("pressure_hpa"),
            rhum_pct=latest.get("relative_humidity_pct"),
            imputed_temp_c=float(latest.get("imputed_temperature_c") or 20.0),
            imputed_pres_hpa=float(latest.get("imputed_pressure_hpa") or 1013.0),
            imputed_rhum_pct=float(latest.get("imputed_relative_humidity_pct") or 65.0),
            is_anomaly=bool(latest.get("is_anomaly")),
            root_cause=str(latest.get("probable_category") or "normal"),
            confidence=float(latest.get("confidence") or 0.9),
            pres_roc_3h=pres_roc_3h,
        )
        return {
            "station_id": station_id,
            "imd_alert_color": assessment.imd_alert_color.value,
            "hazard_type": assessment.hazard_type.value,
            "assimilation_action": assessment.assimilation_action.value,
            "heat_index_c": assessment.heat_index_c,
            "wet_bulb_c": assessment.wet_bulb_c,
            "dew_point_c": assessment.dew_point_c,
            "heat_regime": assessment.heat_regime,
            "hi_uncertainty_c": assessment.hi_uncertainty_c,
            "nwp_obs_weight": assessment.nwp_obs_weight,
            "secondary_hazards": list(assessment.secondary_hazards),
            "trust_score": assessment.trust_score,
            "quarantined_faults": quarantined_count,
            "advisory_message": assessment.advisory_message,
        }

    def get_realtime_stats(self) -> dict[str, Any]:
        """Aggregate real-time streaming latency metrics across all active stations."""
        latencies: list[float] = []
        total_alerts = 0
        with self._engines_lock:
            engines = list(self._station_engines.values())
        for engine in engines:
            st = engine.get_stats()
            if st.total_processed > 0:
                latencies.extend(engine.get_latencies_snapshot())
                total_alerts += st.total_alerts
        if not latencies:
            return {
                "active_stations": len(engines),
                "total_processed": 0,
                "total_alerts": 0,
                "mean_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "max_latency_ms": 0.0,
            }
        arr = np.asarray(latencies, dtype=float)
        return {
            "active_stations": len(engines),
            "total_processed": len(latencies),
            "total_alerts": total_alerts,
            "mean_latency_ms": round(float(arr.mean()), 2),
            "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
            "max_latency_ms": round(float(arr.max()), 2),
        }

    def poll_public_weather(
        self,
        cluster_id: str = "default",
        inject_fault: bool = False,
        station_index: int = 0,
        allow_local_fallback: bool = True,
        opener: Any = None,
    ) -> dict[str, Any]:
        """Fetch live readings from public-apis Weather providers and run real-time detection."""
        batch = fetch_live_weather_network(
            cluster_id=cluster_id,
            project_root=self.project_root,
            opener=opener,
            target_index=station_index,
            allow_local_fallback=allow_local_fallback,
        )
        idx = int(batch.get("target_index", 0))
        target_payload = dict(batch["target_payload"])
        if inject_fault:
            target_payload["temperature_c"] = 55.4
            target_payload["relative_humidity_pct"] = 95.5
            batch["stations"][idx]["temperature_c"] = 55.4
            batch["stations"][idx]["relative_humidity_pct"] = 95.5
        detection = self.ingest_observation(target_payload)
        return {
            **detection,
            "provider": batch["provider"],
            "cluster_id": batch["cluster_id"],
            "cluster_label": batch["cluster_label"],
            "fetch_ms": batch["fetch_ms"],
            "target_index": idx,
            "station_count": int(batch.get("station_count", len(batch["stations"]))),
            "public_stations": batch["stations"],
            "realtime_stats": self.get_realtime_stats(),
        }

    def ingest_batch(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        """Validate and process a list of JSON observation objects."""
        if not isinstance(items, list) or not items:
            raise SchemaValidationError("Batch payload must be a non-empty list of observations.")
        results = [self.ingest_observation(item) for item in items]
        return {
            "processed": len(results),
            "anomalies": sum(1 for r in results if r["is_anomaly"]),
            "results": results,
        }

    def get_station_health(self, station_id: str) -> dict[str, Any]:
        """Compute per-station health summary using stored detection results when available."""
        stored = self.repository.query_observations(station_id=station_id, limit=336)
        if stored and all(r.get("imputed_temperature_c") is not None for r in stored):
            pred = pd.DataFrame(stored).rename(
                columns={
                    "timestamp": "time",
                    "station_id": "station",
                    "temperature_c": "temp",
                    "pressure_hpa": "pres",
                    "relative_humidity_pct": "rhum",
                    "is_anomaly": "is_anomaly_pred",
                    "root_cause": "root_cause_pred",
                }
            )
            pred["is_anomaly_pred"] = pred["is_anomaly_pred"].astype(bool)
        else:
            raw_rows = self.repository.get_raw_observations(station_id=station_id)
            if not raw_rows:
                raise KeyError(f"Station '{station_id}' not found.")
            recent_rows = raw_rows[-336:]
            df = pd.DataFrame(recent_rows).rename(
                columns={
                    "timestamp": "time",
                    "station_id": "station",
                    "temperature_c": "temp",
                    "pressure_hpa": "pres",
                    "relative_humidity_pct": "rhum",
                }
            )
            pred = self.detector.predict_dataframe(df, compute_shap=False)
        report = self.detector.assess_sensor_health(pred, station_id=station_id, window_hours=168)
        return {
            "station_id": report.station,
            "overall_status": report.overall_status.value,
            "overall_score": report.overall_score,
            "parameter_scores": report.parameter_scores,
            "parameter_statuses": {k: v.value for k, v in report.parameter_statuses.items()},
            "drift_estimates": report.drift_estimates,
            "estimated_rul_hours": report.estimated_rul_hours or {},
            "min_rul_hours": report.min_rul_hours,
            "adaptive_sampling_mode": report.adaptive_sampling_mode,
            "anomaly_rate_pct": report.anomaly_rate_pct,
            "maintenance_actions": list(report.maintenance_actions),
        }


_LOGGER = logging.getLogger("skyguard.api")

_SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def _parse_bounded_int(
    raw: str | None,
    *,
    default: int,
    min_val: int,
    max_val: int,
    field_name: str,
) -> int:
    """Parse an integer query parameter and clamp within safe API bounds."""
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Query parameter '{field_name}' must be an integer.") from exc
    if val < min_val:
        raise ValueError(f"Query parameter '{field_name}' must be >= {min_val}.")
    return min(val, max_val)


def _sanitize_json_value(value: Any) -> Any:
    """Recursively convert non-finite floats and NumPy scalars for strict RFC 8259 JSON."""
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (bytes, bytearray, str)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dispatch_request(
    service: SkyGuardService,
    method: str,
    raw_path: str,
    body: bytes = b"",
    content_type: str = "application/json",
) -> tuple[int, str, bytes, dict[str, str]]:
    """Pure HTTP route dispatcher implementing SAD section 8 & TAD section 9."""
    parsed = urlparse(raw_path)
    path = parsed.path
    qs = parse_qs(parsed.query)
    extra_headers: dict[str, str] = dict(_SECURITY_HEADERS)

    def _json_resp(code: int, payload: Any) -> tuple[int, str, bytes, dict[str, str]]:
        safe_payload = _sanitize_json_value(payload)
        encoded = json.dumps(safe_payload, allow_nan=False).encode("utf-8")
        headers = {**extra_headers, "Cache-Control": "no-store"}
        return code, "application/json; charset=utf-8", encoded, headers

    max_bytes = service.config.max_upload_mb * 1024 * 1024
    if len(body) > max_bytes:
        return _json_resp(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": f"Payload exceeds {service.config.max_upload_mb} MB limit."})

    if method in ("GET", "HEAD"):
        html_headers = {**extra_headers, "Cache-Control": "no-store"}
        if path == "/healthz":
            return _json_resp(HTTPStatus.OK, {"status": "ok", "model_version": MODEL_VERSION})
        if path == "/":
            return HTTPStatus.OK, "text/html; charset=utf-8", OPERATOR_UI_HTML.encode("utf-8"), html_headers
        if path == "/dashboard":
            if service.dashboard_html_path and service.dashboard_html_path.exists():
                return (
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    service.dashboard_html_path.read_bytes(),
                    html_headers,
                )
            return _json_resp(HTTPStatus.NOT_FOUND, {"error": "Dashboard HTML not generated yet. Run skyguard.cli run first."})
        if path == "/observations":
            try:
                limit = _parse_bounded_int(
                    qs.get("limit", [None])[0], default=300, min_val=1, max_val=2000, field_name="limit"
                )
            except ValueError as exc:
                return _json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            obs = service.repository.query_observations(
                station_id=qs.get("station_id", [None])[0],
                limit=limit,
            )
            return _json_resp(HTTPStatus.OK, {"observations": obs})
        if path == "/stations":
            return _json_resp(HTTPStatus.OK, {"stations": service.repository.list_stations()})
        if path == "/stations/metadata":
            meta_path = (
                service.project_root / "dataset" / "stations_metadata.csv"
                if service.project_root
                else Path("dataset/stations_metadata.csv")
            )
            if meta_path.exists():
                meta_records = pd.read_csv(meta_path).to_dict(orient="records")
                return _json_resp(HTTPStatus.OK, {"stations": meta_records})
            return _json_resp(HTTPStatus.OK, {"stations": []})
        m_health = re.fullmatch(r"/stations/([^/]+)/health", path)
        if m_health:
            try:
                return _json_resp(HTTPStatus.OK, service.get_station_health(unquote(m_health.group(1))))
            except KeyError as exc:
                return _json_resp(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        if path == "/alerts":
            try:
                limit = _parse_bounded_int(
                    qs.get("limit", [None])[0], default=100, min_val=1, max_val=1000, field_name="limit"
                )
                offset = _parse_bounded_int(
                    qs.get("offset", [None])[0], default=0, min_val=0, max_val=100000, field_name="offset"
                )
            except ValueError as exc:
                return _json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            live_only = qs.get("live_only", [""])[0].lower() in ("1", "true", "yes")
            alerts = service.repository.query_alerts(
                station_id=qs.get("station_id", [None])[0],
                severity=qs.get("severity", [None])[0],
                status=qs.get("status", [None])[0],
                category=qs.get("category", [None])[0],
                start_time=qs.get("start_time", [None])[0],
                end_time=qs.get("end_time", [None])[0],
                live_only=live_only,
                limit=limit,
                offset=offset,
            )
            return _json_resp(HTTPStatus.OK, {"alerts": [asdict(a) for a in alerts]})
        if path == "/alerts/export":
            live_only = qs.get("live_only", [""])[0].lower() in ("1", "true", "yes")
            csv_out = service.repository.export_alerts_csv(
                station_id=qs.get("station_id", [None])[0],
                severity=qs.get("severity", [None])[0],
                status=qs.get("status", [None])[0],
                category=qs.get("category", [None])[0],
                start_time=qs.get("start_time", [None])[0],
                end_time=qs.get("end_time", [None])[0],
                live_only=live_only,
            )
            extra_headers["Content-Disposition"] = 'attachment; filename="skyguard_alerts.csv"'
            return HTTPStatus.OK, "text/csv; charset=utf-8", csv_out.encode("utf-8"), extra_headers
        if path == "/metrics":
            reg = service.repository.get_latest_model_metrics()
            return _json_resp(HTTPStatus.OK, reg or {"model_version": MODEL_VERSION, "metrics": {}})
        if path == "/disaster/status":
            sid = qs.get("station_id", ["10637"])[0] or "10637"
            return _json_resp(HTTPStatus.OK, service.get_disaster_status(sid))
        if path == "/public-apis/weather":
            clusters = [
                {"id": cid, "label": info["label"], "stations": info["stations"]}
                for cid, info in STATION_CLUSTERS.items()
            ]
            return _json_resp(HTTPStatus.OK, {"providers": PUBLIC_WEATHER_APIS, "clusters": clusters})
        if path == "/realtime/stats":
            return _json_resp(HTTPStatus.OK, service.get_realtime_stats())
        if path == "/esp32/info":
            reg = service.repository.get_latest_model_metrics()
            edge_info = (reg.get("metrics", {}).get("edge_esp32", {}) if reg else {})
            header_path = (
                service.project_root / "outputs" / "esp32" / "skyguard_esp32_model.h"
                if service.project_root
                else Path("outputs/esp32/skyguard_esp32_model.h")
            )
            preview = header_path.read_text(encoding="utf-8")[:4000] if header_path.exists() else ""
            return _json_resp(HTTPStatus.OK, {**edge_info, "header_preview": preview})
        if path == "/esp32/header":
            header_path = (
                service.project_root / "outputs" / "esp32" / "skyguard_esp32_model.h"
                if service.project_root
                else Path("outputs/esp32/skyguard_esp32_model.h")
            )
            if not header_path.exists():
                return _json_resp(HTTPStatus.NOT_FOUND, {"error": "ESP32 header not generated yet."})
            extra_headers["Content-Disposition"] = 'attachment; filename="skyguard_esp32_model.h"'
            return HTTPStatus.OK, "text/plain; charset=utf-8", header_path.read_bytes(), extra_headers
        if path == "/esp32/sketch":
            sketch_path = (
                service.project_root / "firmware" / "esp32_skyguard" / "esp32_skyguard.ino"
                if service.project_root
                else Path("firmware/esp32_skyguard/esp32_skyguard.ino")
            )
            if not sketch_path.exists():
                return _json_resp(HTTPStatus.NOT_FOUND, {"error": "ESP32 sketch not generated yet."})
            extra_headers["Content-Disposition"] = 'attachment; filename="esp32_skyguard.ino"'
            return HTTPStatus.OK, "text/plain; charset=utf-8", sketch_path.read_bytes(), extra_headers
        return _json_resp(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    if method == "POST":
        try:
            if path == "/datasets/upload":
                if "application/json" in content_type:
                    obj = json.loads(body.decode("utf-8"))
                    res = service.upload_csv_text(str(obj.get("csv_text", "")), str(obj.get("source_name", "upload.csv")))
                else:
                    res = service.upload_csv_text(body.decode("utf-8"), "upload.csv")
                return _json_resp(HTTPStatus.OK, res)
            if path == "/observations":
                obj = json.loads(body.decode("utf-8"))
                return _json_resp(HTTPStatus.OK, service.ingest_observation(obj))
            if path == "/observations/batch":
                obj = json.loads(body.decode("utf-8"))
                items = obj.get("observations", obj) if isinstance(obj, dict) else obj
                return _json_resp(HTTPStatus.OK, service.ingest_batch(items))
            if path == "/disaster/simulate":
                obj = json.loads(body.decode("utf-8"))
                scenario = str(obj.get("scenario", "normal"))
                sid = str(obj.get("station_id", "10637"))
                return _json_resp(HTTPStatus.OK, service.simulate_disaster(scenario=scenario, station_id=sid))
            if path == "/realtime/poll-public":
                obj = json.loads(body.decode("utf-8")) if body else {}
                cluster_id = str(obj.get("cluster_id", "default"))
                inject_fault = bool(obj.get("inject_fault", False))
                allow_fallback = bool(obj.get("allow_local_fallback", True))
                try:
                    station_index = int(obj.get("station_index", 0))
                except (TypeError, ValueError):
                    station_index = 0
                try:
                    return _json_resp(
                        HTTPStatus.OK,
                        service.poll_public_weather(
                            cluster_id=cluster_id,
                            inject_fault=inject_fault,
                            station_index=station_index,
                            allow_local_fallback=allow_fallback,
                        ),
                    )
                except OSError as exc:
                    return _json_resp(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": f"Public Weather API unreachable: {exc}"},
                    )
            return _json_resp(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except (SchemaValidationError, json.JSONDecodeError, UnicodeDecodeError, pd.errors.ParserError) as exc:
            return _json_resp(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})

    if method == "PATCH":
        m_alert = re.fullmatch(r"/alerts/(\d+)", path)
        if not m_alert:
            return _json_resp(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        alert_id = int(m_alert.group(1))
        try:
            obj = json.loads(body.decode("utf-8"))
            status_val = obj.get("status")
            if not status_val:
                raise SchemaValidationError("Missing 'status' field.")
            updated = service.repository.update_alert_status(
                alert_id=alert_id,
                new_status=str(status_val),
                operator_note=obj.get("operator_note"),
            )
            return _json_resp(HTTPStatus.OK, asdict(updated))
        except KeyError as exc:
            return _json_resp(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except (ValueError, json.JSONDecodeError) as exc:
            return _json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return _json_resp(HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"Unsupported method: {method}"})


def create_http_server(
    service: SkyGuardService,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP REST server implementing SAD section 8 endpoints."""

    class _Handler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            max_bytes = service.config.max_upload_mb * 1024 * 1024
            try:
                raw_len = self.headers.get("Content-Length", "0")
                length = int(raw_len)
                if length < 0 or length > max_bytes:
                    code = int(HTTPStatus.UNPROCESSABLE_ENTITY)
                    resp_ctype = "application/json; charset=utf-8"
                    payload = json.dumps(
                        {"error": f"Payload exceeds {service.config.max_upload_mb} MB limit."}
                    ).encode("utf-8")
                    extra = dict(_SECURITY_HEADERS)
                else:
                    body = self.rfile.read(length) if length > 0 else b""
                    ctype = self.headers.get("Content-Type", "application/json")
                    code, resp_ctype, payload, extra = dispatch_request(
                        service, method, self.path, body, ctype
                    )
            except ValueError:
                code = int(HTTPStatus.BAD_REQUEST)
                resp_ctype = "application/json; charset=utf-8"
                payload = json.dumps({"error": "Invalid Content-Length header."}).encode("utf-8")
                extra = dict(_SECURITY_HEADERS)
            except Exception:
                _LOGGER.exception("Unhandled error while servicing %s %s", method, self.path)
                code = int(HTTPStatus.INTERNAL_SERVER_ERROR)
                resp_ctype = "application/json; charset=utf-8"
                payload = json.dumps({"error": "Internal server error."}).encode("utf-8")
                extra = dict(_SECURITY_HEADERS)
            self.send_response(code)
            self.send_header("Content-Type", resp_ctype)
            self.send_header("Content-Length", str(len(payload)))
            for k, v in extra.items():
                self.send_header(k, v)
            self.end_headers()
            try:
                if method != "HEAD":
                    self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                return

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            self._handle("GET")

        def do_HEAD(self) -> None:
            self._handle("HEAD")

        def do_POST(self) -> None:
            self._handle("POST")

        def do_PATCH(self) -> None:
            self._handle("PATCH")

    return ThreadingHTTPServer((host, port), _Handler)


def build_default_service(project_root: Path) -> SkyGuardService:
    """Create a ready-to-serve SkyGuardService using cached model if compatible and pre-seeded DB."""
    cfg = RuntimeConfig.from_env(project_root)
    clean_csv = project_root / "dataset" / "processed" / "aws_target_clean_2025.csv"
    clean_df = pd.read_csv(clean_csv)
    train_slice = clean_df.iloc[: len(clean_df) // 2]

    cache_path = project_root / "outputs" / "skyguard_model.joblib"
    detector = SkyGuardDetector.load_model_cache(cache_path)
    if detector is None:
        detector = SkyGuardDetector().fit(train_slice)
        detector.save_model_cache(cache_path)

    repo = SkyGuardRepository(cfg.db_path)

    dash_path = project_root / "outputs" / "skyguard_dashboard.html"
    service = SkyGuardService(
        detector=detector,
        repository=repo,
        config=cfg,
        dashboard_html_path=dash_path,
        project_root=project_root,
    )

    # Seed DB with H2 predictions if empty so the browser UI shows live charts & alerts immediately
    pred_csv = project_root / "outputs" / "skyguard_predictions_2025_h2.csv"
    if not repo.list_stations() and pred_csv.exists():
        pred_df = pd.read_csv(pred_csv)
        repo.save_raw_observations(pred_df, source_name="aws_anomaly_benchmark_2025.csv")
        repo.save_detection_results(pred_df, model_version=cfg.model_version)

    report_json = project_root / "outputs" / "evaluation_report.json"
    if not repo.get_latest_model_metrics() and report_json.exists():
        report_payload = json.loads(report_json.read_text(encoding="utf-8"))
        repo.register_model(
            model_version=cfg.model_version,
            training_rows=len(train_slice),
            feature_schema=list(FEATURE_COLUMNS),
            metrics=report_payload,
        )

    # Warm up streaming engines from the latest 72 hours per stored station (with peer context for target)
    pred_tail_nbr: pd.DataFrame | None = None
    if pred_csv.exists():
        try:
            pdf = pd.read_csv(pred_csv).tail(72)
            nbr_cols = [c for c in pdf.columns if c.startswith("nbr_")]
            if nbr_cols:
                pred_tail_nbr = pdf[["time", *nbr_cols]].copy()
        except Exception:  # noqa: BLE001
            pred_tail_nbr = None

    for st in repo.list_stations():
        sid = str(st["station_id"])
        recent = repo.query_observations(station_id=sid, limit=72)
        if recent:
            warm_df = pd.DataFrame(recent).rename(
                columns={
                    "timestamp": "time",
                    "station_id": "station",
                    "temperature_c": "temp",
                    "pressure_hpa": "pres",
                    "relative_humidity_pct": "rhum",
                }
            )
            if pred_tail_nbr is not None and "nbr_temp_median" not in warm_df.columns:
                warm_df = warm_df.merge(pred_tail_nbr, on="time", how="left")
            service._get_engine(sid).warm_up(warm_df)

    return service
