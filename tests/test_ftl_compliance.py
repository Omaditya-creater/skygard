"""Feature Traceability List (FTL) & TAD compliance test suite (T-01 through T-18)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skyguard.api import SkyGuardService, dispatch_request
from skyguard.config import AlertStatus, CanonicalCategory
from skyguard.detector import SkyGuardDetector
from skyguard.evaluation import evaluate_predictions, summarize_station_health
from skyguard.ingestion import (
    SchemaValidationError,
    build_multi_station_frames,
    validate_and_prepare_dataframe,
)
from skyguard.storage import SkyGuardRepository


def _canonical_df(station_id: str = "AWS001", n: int = 240, offset: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(11 if station_id == "AWS001" else 22)
    times = pd.date_range("2025-06-01 00:00:00+00:00", periods=n, freq="1h", tz="UTC")
    hrs = np.arange(n, dtype=float)
    temp = 16.0 + offset + 5.0 * np.sin(2 * np.pi * hrs / 24.0) + rng.normal(0.0, 0.2, n)
    pres = 1014.0 + 3.0 * np.sin(2 * np.pi * hrs / 96.0) + rng.normal(0.0, 0.15, n)
    rhum = np.clip(68.0 - 15.0 * np.sin(2 * np.pi * hrs / 24.0) + rng.normal(0.0, 1.0, n), 20.0, 96.0)
    return pd.DataFrame(
        {
            "timestamp": times.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "station_id": station_id,
            "temperature_c": np.round(temp, 1),
            "pressure_hpa": np.round(pres, 1),
            "relative_humidity_pct": np.round(rhum, 1),
        }
    )


def test_t01_t02_t03_schema_validation_gaps_and_duplicates() -> None:
    """T-01 valid CSV schema, T-02 missing pressure_hpa, T-03 time gap & duplicate detection."""
    df = _canonical_df("AWS001", 20)
    # Add a duplicate row and remove hour index 10 to create a 2-hour time gap
    dup_row = df.iloc[[3]].copy()
    df_with_gap_and_dup = pd.concat([df.drop(index=10), dup_row], ignore_index=True)

    raw_imm, valid_df, report = validate_and_prepare_dataframe(df_with_gap_and_dup, source_name="t01.csv")
    assert report.total_raw_rows == 20
    assert report.duplicate_rows == 1
    assert report.time_gap_rows >= 1
    assert report.stations == ("AWS001",)
    assert len(raw_imm) == 20
    assert bool(valid_df["is_time_gap"].any()) is True

    # T-02: Remove pressure_hpa -> SchemaValidationError naming pressure_hpa
    bad_df = df.drop(columns=["pressure_hpa"])
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_and_prepare_dataframe(bad_df)
    assert "pressure_hpa" in exc_info.value.missing_columns


def test_t15_t16_t17_multi_station_immutability_and_alert_lifecycle(tmp_path: Path) -> None:
    """T-15 filtered export, T-16 raw immutability vs separate estimate, T-17 multi-station."""
    df_a = _canonical_df("AWS001", 280, offset=0.0)
    df_b = _canonical_df("AWS002", 280, offset=0.4)
    combined = pd.concat([df_a, df_b], ignore_index=True)

    # Inject a spike on AWS001 and a communication sentinel on AWS002
    combined.loc[250, "temperature_c"] = 58.0
    combined.loc[280 + 255, "pressure_hpa"] = -999.9

    raw_imm, valid_df, _ = validate_and_prepare_dataframe(combined)
    frames = build_multi_station_frames(valid_df)
    assert set(frames.keys()) == {"AWS001", "AWS002"}

    detector = SkyGuardDetector().fit(frames["AWS001"].iloc[:220])
    pred_map = detector.predict_multi_station(frames, compute_shap=True)
    assert set(pred_map.keys()) == {"AWS001", "AWS002"}

    repo = SkyGuardRepository(tmp_path / "test_skyguard.db")
    repo.save_raw_observations(raw_imm, source_name="multi.csv")
    for pframe in pred_map.values():
        repo.save_detection_results(pframe, model_version="skyguard-hybrid-1.1.0")

    # T-16: Verify raw_observations kept 58.0 and -999.9 untouched (never overwritten by imputed values)
    raw_a = repo.get_raw_observations("AWS001")
    assert any(r["temperature_c"] == 58.0 for r in raw_a)
    raw_b = repo.get_raw_observations("AWS002")
    assert any(r["pressure_hpa"] == -999.9 for r in raw_b)

    # Verify alert lifecycle transitions & operator notes
    alerts_a = repo.query_alerts(station_id="AWS001")
    assert len(alerts_a) >= 1
    aid = alerts_a[0].alert_id
    assert alerts_a[0].status == AlertStatus.NEW.value
    assert alerts_a[0].probable_category in {c.value for c in CanonicalCategory}

    ack = repo.update_alert_status(aid, AlertStatus.ACKNOWLEDGED, "Technician notified")
    assert ack.status == AlertStatus.ACKNOWLEDGED.value
    assert ack.operator_note == "Technician notified"

    # T-15: Filtered CSV export contains only AWS001 alerts
    csv_text = repo.export_alerts_csv(station_id="AWS001")
    lines = [ln for ln in csv_text.strip().splitlines() if ln]
    assert len(lines) == len(alerts_a) + 1
    assert all(",AWS001," in ln for ln in lines[1:])

    # T-14: Per-station summary
    merged = pd.concat(list(pred_map.values()), ignore_index=True)
    summaries = summarize_station_health(merged)
    assert {s["station_id"] for s in summaries} == {"AWS001", "AWS002"}


def test_t08_evaluation_pr_auc_and_baseline_comparison() -> None:
    """Verify PRD section 9 & TAD section 10 PR-AUC, per-category, delay, and baseline metrics."""
    df = _canonical_df("AWS001", 320)
    _, valid_df, _ = validate_and_prepare_dataframe(df)
    detector = SkyGuardDetector().fit(valid_df.iloc[:220])

    test_df = valid_df.iloc[220:].copy().reset_index(drop=True)
    test_df["is_anomaly"] = 0
    test_df["true_root_cause"] = "NORMAL"
    test_df["episode_id"] = ""

    test_df.loc[40, "temp"] = 56.0
    test_df.loc[40, "is_anomaly"] = 1
    test_df.loc[40, "true_root_cause"] = "SENSOR_SPIKE"
    test_df.loc[40, "episode_id"] = "EP_SPIKE_1"

    pred = detector.predict_dataframe(test_df, compute_shap=False)
    eval_sum = evaluate_predictions(test_df, pred, bounds=detector.bounds)
    assert 0.0 <= eval_sum.pr_auc <= 1.0
    assert eval_sum.confusion["tp"] >= 1
    assert "SENSOR_SPIKE" in eval_sum.per_category_metrics
    assert "baseline_f1" in eval_sum.baseline_comparison


def test_http_api_upload_observation_422_and_alerts(tmp_path: Path) -> None:
    """Verify SAD section 8 / TAD section 9 HTTP endpoints end-to-end."""
    df = _canonical_df("AWS001", 260)
    _, valid_df, _ = validate_and_prepare_dataframe(df)
    frames = build_multi_station_frames(valid_df)
    detector = SkyGuardDetector().fit(frames["AWS001"].iloc[:220])
    repo = SkyGuardRepository(tmp_path / "api.db")
    service = SkyGuardService(detector=detector, repository=repo)

    # 1. Invalid observation -> HTTP 422
    code, _, raw_body, _ = dispatch_request(
        service,
        "POST",
        "/observations",
        json.dumps({"station_id": "AWS001", "temperature_c": 20.0}).encode("utf-8"),
    )
    assert code == 422
    assert "error" in json.loads(raw_body.decode("utf-8"))

    # 2. CSV upload endpoint (/datasets/upload)
    csv_payload = df.tail(24).to_csv(index=False).encode("utf-8")
    code, _, up_body, _ = dispatch_request(service, "POST", "/datasets/upload", csv_payload, content_type="text/csv")
    assert code == 200
    assert json.loads(up_body.decode("utf-8"))["valid_rows"] == 24

    # 3. Valid observation (spike) -> HTTP 200 & TAD section 3 response
    code, _, obs_body, _ = dispatch_request(
        service,
        "POST",
        "/observations",
        json.dumps(
            {
                "timestamp": "2025-06-15T12:00:00Z",
                "station_id": "AWS001",
                "temperature_c": 57.5,
                "pressure_hpa": 1012.0,
                "relative_humidity_pct": 95.0,
            }
        ).encode("utf-8"),
    )
    assert code == 200
    body = json.loads(obs_body.decode("utf-8"))
    assert body["is_anomaly"] is True
    assert body["station_id"] == "AWS001"
    assert "model_version" in body
    assert "temperature_c" in body["affected_parameters"]

    # 4. GET /stations, GET /stations/AWS001/health, and GET /
    code, _, st_body, _ = dispatch_request(service, "GET", "/stations")
    assert code == 200
    assert json.loads(st_body.decode("utf-8"))["stations"][0]["station_id"] == "AWS001"

    code, _, hl_body, _ = dispatch_request(service, "GET", "/stations/AWS001/health")
    assert code == 200
    assert json.loads(hl_body.decode("utf-8"))["station_id"] == "AWS001"

    code, _, obs_q_body, _ = dispatch_request(service, "GET", "/observations?station_id=AWS001&limit=50")
    assert code == 200
    assert len(json.loads(obs_q_body.decode("utf-8"))["observations"]) >= 1

    code, ctype, ui_body, _ = dispatch_request(service, "GET", "/")
    assert code == 200 and "text/html" in ctype and b"SkyGuard AI" in ui_body

    # 5. GET /alerts & PATCH /alerts/{id}
    code, _, al_body, _ = dispatch_request(service, "GET", "/alerts?station_id=AWS001")
    assert code == 200
    alerts = json.loads(al_body.decode("utf-8"))["alerts"]
    assert len(alerts) >= 1
    alert_id = alerts[0]["alert_id"]

    code, _, patch_body, _ = dispatch_request(
        service,
        "PATCH",
        f"/alerts/{alert_id}",
        json.dumps({"status": "acknowledged", "operator_note": "Checked by API test"}).encode("utf-8"),
    )
    assert code == 200
    assert json.loads(patch_body.decode("utf-8"))["status"] == "acknowledged"

    # 6. GET /alerts/export & GET /esp32/info
    code, ctype, csv_bytes, _ = dispatch_request(service, "GET", "/alerts/export?station_id=AWS001")
    assert code == 200 and "text/csv" in ctype
    assert "alert_id,station_id,timestamp" in csv_bytes.decode("utf-8")

    code, _, esp_body, _ = dispatch_request(service, "GET", "/esp32/info")
    assert code == 200
    assert "header_preview" in json.loads(esp_body.decode("utf-8"))

    code, _, meta_body, _ = dispatch_request(service, "GET", "/stations/metadata")
    assert code == 200
    assert "stations" in json.loads(meta_body.decode("utf-8"))

    # 7. MoES / IMD Disaster Management Simulation & Status Endpoints
    code, _, cyc_body, _ = dispatch_request(
        service,
        "POST",
        "/disaster/simulate",
        json.dumps({"scenario": "cyclone_landfall", "station_id": "AWS001"}).encode("utf-8"),
    )
    assert code == 200
    cyc = json.loads(cyc_body.decode("utf-8"))
    assert cyc["is_anomaly"] is False
    assert cyc["disaster_assessment"]["imd_alert_color"] == "red"
    assert cyc["disaster_assessment"]["hazard_type"] == "CYCLONE_PRESSURE_DROP"
    assert cyc["disaster_assessment"]["assimilation_action"] == "TRUST_EMERGENCY"

    code, _, fake_body, _ = dispatch_request(
        service,
        "POST",
        "/disaster/simulate",
        json.dumps({"scenario": "fake_heatwave_spike", "station_id": "AWS001"}).encode("utf-8"),
    )
    assert code == 200
    fake = json.loads(fake_body.decode("utf-8"))
    assert fake["is_anomaly"] is True
    assert fake["disaster_assessment"]["hazard_type"] == "FALSE_DISASTER_PREVENTED"
    assert fake["disaster_assessment"]["assimilation_action"] == "QUARANTINE_USE_IMPUTED"

    code, _, hw_body, _ = dispatch_request(
        service,
        "POST",
        "/disaster/simulate",
        json.dumps({"scenario": "severe_heatwave", "station_id": "AWS001"}).encode("utf-8"),
    )
    assert code == 200
    hw = json.loads(hw_body.decode("utf-8"))
    assert hw["is_anomaly"] is False
    assert hw["disaster_assessment"]["hazard_type"] == "HEATWAVE_HAZARD"
    assert hw["disaster_assessment"]["heat_index_c"] >= 44.0

    code, _, st_body, _ = dispatch_request(service, "GET", "/disaster/status?station_id=AWS001")
    assert code == 200
    assert "imd_alert_color" in json.loads(st_body.decode("utf-8"))


def _reject_nonfinite_json(token: str) -> None:
    raise AssertionError(f"Unexpected non-finite JSON token: {token}")


def test_station_health_mixed_iso_timestamps_and_strict_json(tmp_path: Path) -> None:
    """Verify mixed ISO8601 precision timestamps and missing values never break health/UI JSON."""
    idx = pd.date_range("2025-07-01T00:00:00+00:00", periods=360, freq="1h", tz="UTC")
    hrs = np.arange(360, dtype=float)
    base_df = pd.DataFrame(
        {
            "time": [ts.isoformat() for ts in idx],
            "station": ["10637"] * 360,
            "temp": 20.0 + 4.0 * np.sin(2.0 * np.pi * hrs / 24.0),
            "pres": 1014.0 + 1.5 * np.cos(2.0 * np.pi * hrs / 24.0),
            "rhum": 62.0 - 8.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        }
    )
    detector = SkyGuardDetector().fit(base_df)
    repo = SkyGuardRepository(tmp_path / "mixed_iso.db")
    repo.save_raw_observations(base_df, source_name="baseline.csv")
    repo.save_detection_results(
        detector.predict_dataframe(base_df, compute_shap=False),
        model_version="test-v1",
    )
    service = SkyGuardService(detector=detector, repository=repo)

    # Inject a live microsecond ISO timestamp + a missing humidity row to replicate production DB mix
    live_rows = [
        {
            "timestamp": "2026-12-12T14:03:19.837296+00:00",
            "station_id": "10637",
            "temperature_c": 22.5,
            "pressure_hpa": 1013.8,
            "relative_humidity_pct": 58.0,
        },
        {
            "timestamp": "2026-12-12T14:03:20.139548+00:00",
            "station_id": "10637",
            "temperature_c": 23.0,
            "pressure_hpa": 1013.5,
            "relative_humidity_pct": None,
        },
    ]
    for row in live_rows:
        code, _, raw_resp, _ = dispatch_request(
            service, "POST", "/observations", json.dumps(row).encode("utf-8")
        )
        assert code == 200, raw_resp.decode("utf-8")

    startup_routes = [
        "/metrics",
        "/stations",
        "/stations/metadata",
        "/stations/10637/health",
        "/observations?station_id=10637&limit=300",
        "/disaster/status?station_id=10637",
        "/alerts?limit=50",
    ]
    for route in startup_routes:
        code, ctype, raw_body, _ = dispatch_request(service, "GET", route)
        assert code == 200, f"{route} returned {code}: {raw_body.decode('utf-8', errors='replace')}"
        assert "application/json" in ctype
        parsed = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_nonfinite_json)
        assert isinstance(parsed, dict)

    health_code, _, health_raw, _ = dispatch_request(service, "GET", "/stations/10637/health")
    assert health_code == 200
    health = json.loads(health_raw.decode("utf-8"), parse_constant=_reject_nonfinite_json)
    assert health["station_id"] == "10637"
    assert "overall_status" in health

    # UI boot path must contain failsafe preloader recovery so frontend never hangs
    ui_code, ui_ctype, ui_raw, _ = dispatch_request(service, "GET", "/")
    assert ui_code == 200
    assert "text/html" in ui_ctype
    html = ui_raw.decode("utf-8")
    assert "bootFailsafe" in html
    assert "safeFetch" in html
    assert "finally" in html and "finishBoot()" in html


def test_upload_csv_returns_visualization_series_and_unslop_ui(tmp_path: Path) -> None:
    """Verify /datasets/upload returns station series/anomalies for Tab 3 charts and UI stays unslopped."""
    idx = pd.date_range("2025-07-01T00:00:00+00:00", periods=240, freq="1h", tz="UTC")
    hrs = np.arange(240, dtype=float)
    base_df = pd.DataFrame(
        {
            "time": [ts.isoformat() for ts in idx],
            "station": ["10637"] * 240,
            "temp": 22.0 + 4.0 * np.sin(2.0 * np.pi * hrs / 24.0),
            "pres": 1013.0 + 1.5 * np.cos(2.0 * np.pi * hrs / 24.0),
            "rhum": 60.0 - 8.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        }
    )
    detector = SkyGuardDetector().fit(base_df)
    repo = SkyGuardRepository(tmp_path / "upload_viz.db")
    service = SkyGuardService(detector=detector, repository=repo)

    # Multi-station upload CSV with an injected spike anomaly
    up_idx = pd.date_range("2025-08-01T00:00:00+00:00", periods=24, freq="1h", tz="UTC")
    rows = []
    for i, ts in enumerate(up_idx):
        rows.append(
            {
                "timestamp": ts.isoformat(),
                "station_id": "STN_BBSR_01",
                "temperature_c": 56.0 if i == 12 else 28.0 + 2.0 * np.sin(i / 4.0),
                "pressure_hpa": 1009.0,
                "relative_humidity_pct": 95.0 if i == 12 else 72.0,
            }
        )
        rows.append(
            {
                "timestamp": ts.isoformat(),
                "station_id": "STN_CTC_03",
                "temperature_c": 27.8 + 2.0 * np.sin(i / 4.0),
                "pressure_hpa": 1009.2,
                "relative_humidity_pct": 71.0,
            }
        )
    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")

    code, _, raw_body, _ = dispatch_request(
        service,
        "POST",
        "/datasets/upload",
        json.dumps({"csv_text": csv_bytes.decode("utf-8"), "source_name": "odisha_test.csv"}).encode("utf-8"),
    )
    assert code == 200
    payload = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_nonfinite_json)
    assert payload["valid_rows"] == 48
    assert payload["alerts_generated"] >= 1
    assert set(payload["stations"]) == {"STN_BBSR_01", "STN_CTC_03"}
    assert len(payload["station_summaries"]) == 2
    assert isinstance(payload["root_cause_counts"], dict) and len(payload["root_cause_counts"]) >= 1
    assert len(payload["anomalies"]) >= 1
    assert "STN_BBSR_01" in payload["series_by_station"]
    bbsr = payload["series_by_station"]["STN_BBSR_01"]
    assert len(bbsr["timestamps"]) == 24
    assert any(bbsr["is_anomaly"])

    ui_code, _, ui_raw, _ = dispatch_request(service, "GET", "/")
    assert ui_code == 200
    html = ui_raw.decode("utf-8")
    for token in (
        "uploadChartDiv",
        "uploadCauseDiv",
        "uploadStationSel",
        "uploadStationsBody",
        "uploadAnomBody",
        "tabular-nums",
        "renderUploadVisualization",
    ):
        assert token in html


def test_realtime_score_last_equivalence_and_public_weather_poll(tmp_path: Path) -> None:
    """Verify score_last matches score(), public-apis weather adapters work, and streaming latency is low."""
    import io
    import urllib.error
    from contextlib import contextmanager

    from skyguard.public_weather import fetch_live_weather_network
    from skyguard.streaming import RealTimeStreamEngine

    idx = pd.date_range("2025-07-01T00:00:00+00:00", periods=240, freq="1h", tz="UTC")
    hrs = np.arange(240, dtype=float)
    base_df = pd.DataFrame(
        {
            "time": [ts.isoformat() for ts in idx],
            "station": ["10637"] * 240,
            "temp": 22.0 + 4.0 * np.sin(2.0 * np.pi * hrs / 24.0),
            "pres": 1013.0 + 1.5 * np.cos(2.0 * np.pi * hrs / 24.0),
            "rhum": 60.0 - 8.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        }
    )
    detector = SkyGuardDetector().fit(base_df)

    # 1. Exact numerical equivalence between score_last() and score() on tail row
    for sub_df in (base_df.tail(5), base_df.tail(72)):
        full_res = detector.lstm_ae.score(sub_df)
        last_res = detector.lstm_ae.score_last(sub_df)
        assert np.isclose(full_res.recon_mse[-1], last_res.recon_mse[0], atol=1e-7)
        assert np.isclose(full_res.anomaly_prob[-1], last_res.anomaly_prob[0], atol=1e-7)

    # 2. Fast RealTimeStreamEngine throughput
    engine = RealTimeStreamEngine(detector, window_hours=72)
    engine.warm_up(base_df.tail(72))
    for i in range(10):
        h = float(240 + i + 1)
        obs = {
            "time": (idx[-1] + pd.Timedelta(hours=i + 1)).isoformat(),
            "station": "10637",
            "temp": round(22.0 + 4.0 * np.sin(2.0 * np.pi * h / 24.0), 3),
            "pres": round(1013.0 + 1.5 * np.cos(2.0 * np.pi * h / 24.0), 3),
            "rhum": round(60.0 - 8.0 * np.sin(2.0 * np.pi * h / 24.0), 3),
        }
        res, _ = engine.process_observation(obs, compute_shap_on_alert=False)
        assert res.is_anomaly is False
    stats = engine.get_stats()
    assert stats.total_processed == 10
    assert stats.p95_latency_ms < 500.0

    # 3. Public-APIs Open-Meteo primary batch + MET Norway fallback (offline deterministic mock)
    @contextmanager
    def _mock_open_meteo(req: object, timeout: float = 6.0):
        payload = [
            {"current": {"time": "2026-12-12T15:00", "temperature_2m": 27.4, "surface_pressure": 1011.8, "relative_humidity_2m": 68.0}}
            for _ in range(5)
        ]
        yield io.BytesIO(json.dumps(payload).encode("utf-8"))

    batch = fetch_live_weather_network("bhubaneswar_cyclone", opener=_mock_open_meteo)
    assert batch["provider"] == "Open-Meteo (public-apis)"
    assert len(batch["stations"]) == 5
    assert batch["target_payload"]["station_id"] == "IMD_BBSR"
    assert batch["target_payload"]["nbr_temp_median"] == 27.4

    @contextmanager
    def _mock_met_fallback(req: object, timeout: float = 6.0):
        url = getattr(req, "full_url", "")
        if "open-meteo" in url:
            raise urllib.error.URLError("offline test")
        met_payload = {
            "properties": {
                "timeseries": [
                    {
                        "time": "2026-12-12T15:00:00Z",
                        "data": {
                            "instant": {
                                "details": {
                                    "air_temperature": 26.1,
                                    "air_pressure_at_sea_level": 1012.4,
                                    "relative_humidity": 65.0,
                                }
                            }
                        },
                    }
                ]
            }
        }
        yield io.BytesIO(json.dumps(met_payload).encode("utf-8"))

    fb_batch = fetch_live_weather_network("delhi_heatwave", opener=_mock_met_fallback)
    assert fb_batch["provider"] == "MET Norway (public-apis)"
    assert fb_batch["target_payload"]["station_id"] == "IMD_SFD"

    # 4. API endpoints + service.poll_public_weather integration
    repo = SkyGuardRepository(tmp_path / "pub_rt.db")
    service = SkyGuardService(detector=detector, repository=repo)
    poll_out = service.poll_public_weather("bhubaneswar_cyclone", inject_fault=True, opener=_mock_open_meteo)
    assert poll_out["is_anomaly"] is True
    assert poll_out["provider"] == "Open-Meteo (public-apis)"
    assert poll_out["realtime_stats"]["total_processed"] == 1

    c1, _, b1, _ = dispatch_request(service, "GET", "/public-apis/weather")
    assert c1 == 200 and len(json.loads(b1.decode("utf-8"))["providers"]) >= 5
    c2, _, b2, _ = dispatch_request(service, "GET", "/realtime/stats")
    assert c2 == 200 and json.loads(b2.decode("utf-8"))["total_processed"] == 1
    c3, _, b3, _ = dispatch_request(service, "GET", "/")
    assert c3 == 200 and b"pollPublicWeather" in b3 and b"btnAutoStream" in b3


def test_ecc_security_headers_query_bounds_xss_and_concurrency(tmp_path: Path) -> None:
    """Verify ECC security headers, query bounds, HTML XSS escaping, and thread-safe ingestion."""
    from concurrent.futures import ThreadPoolExecutor

    idx = pd.date_range("2025-07-01T00:00:00+00:00", periods=240, freq="1h", tz="UTC")
    hrs = np.arange(240, dtype=float)
    base_df = pd.DataFrame(
        {
            "time": [ts.isoformat() for ts in idx],
            "station": ["10637"] * 240,
            "temp": 22.0 + 4.0 * np.sin(2.0 * np.pi * hrs / 24.0),
            "pres": 1013.0 + 1.5 * np.cos(2.0 * np.pi * hrs / 24.0),
            "rhum": 60.0 - 8.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        }
    )
    detector = SkyGuardDetector().fit(base_df)
    repo = SkyGuardRepository(tmp_path / "ecc_sec.db")
    service = SkyGuardService(detector=detector, repository=repo)

    # 1. Security response headers on API & UI
    code, _, _, headers = dispatch_request(service, "GET", "/metrics")
    assert code == 200
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert headers.get("X-Frame-Options") == "DENY"
    assert headers.get("Referrer-Policy") == "no-referrer"
    assert headers.get("Cache-Control") == "no-store"

    # 2. Query parameter validation & upper-bound clamping
    bad_code, _, bad_body, _ = dispatch_request(service, "GET", "/observations?limit=abc")
    assert bad_code == 400
    assert "integer" in json.loads(bad_body.decode("utf-8"))["error"]

    neg_code, _, _, _ = dispatch_request(service, "GET", "/alerts?limit=-5")
    assert neg_code == 400

    clamp_code, _, _, _ = dispatch_request(service, "GET", "/observations?limit=999999")
    assert clamp_code == 200

    # 3. XSS escaping helpers present & applied in Web UI
    ui_code, _, ui_raw, ui_hdrs = dispatch_request(service, "GET", "/")
    assert ui_code == 200
    assert ui_hdrs.get("X-Frame-Options") == "DENY"
    html = ui_raw.decode("utf-8")
    assert "function escHtml(" in html
    assert "function safeBadgeClass(" in html
    assert "escHtml(a.explanation)" in html
    assert "escHtml(a.station_id)" in html

    # 4. Concurrent real-time observation ingestion under SQLite WAL + engine RLock
    def _ingest_one(i: int) -> bool:
        payload = {
            "timestamp": (idx[-1] + pd.Timedelta(minutes=10 * (i + 1))).isoformat(),
            "station_id": "10637",
            "temperature_c": 22.0 + 0.1 * i,
            "pressure_hpa": 1013.2,
            "relative_humidity_pct": 60.0,
        }
        out = service.ingest_observation(payload)
        return "is_anomaly" in out

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_ingest_one, range(12)))
    assert all(results)
    assert service.get_realtime_stats()["total_processed"] == 12


def test_realtime_station_cycling_and_live_health_sync(tmp_path: Path) -> None:
    """Verify station_index rotation updates distinct stations and computes live 1-row station health."""
    import io
    from contextlib import contextmanager

    idx = pd.date_range("2025-07-01T00:00:00+00:00", periods=240, freq="1h", tz="UTC")
    hrs = np.arange(240, dtype=float)
    base_df = pd.DataFrame(
        {
            "time": [ts.isoformat() for ts in idx],
            "station": ["10637"] * 240,
            "temp": 22.0 + 4.0 * np.sin(2.0 * np.pi * hrs / 24.0),
            "pres": 1013.0 + 1.5 * np.cos(2.0 * np.pi * hrs / 24.0),
            "rhum": 60.0 - 8.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        }
    )
    detector = SkyGuardDetector().fit(base_df)
    repo = SkyGuardRepository(tmp_path / "cycle_rt.db")
    service = SkyGuardService(detector=detector, repository=repo)

    @contextmanager
    def _mock_open_meteo(req: object, timeout: float = 6.0):
        payload = [
            {"current": {"time": "2026-12-14T09:00", "temperature_2m": 26.0 + 0.3 * i, "surface_pressure": 1011.5, "relative_humidity_2m": 67.0}}
            for i in range(5)
        ]
        yield io.BytesIO(json.dumps(payload).encode("utf-8"))

    first = service.poll_public_weather("bhubaneswar_cyclone", station_index=0, opener=_mock_open_meteo)
    second = service.poll_public_weather("bhubaneswar_cyclone", station_index=1, opener=_mock_open_meteo)
    assert first["station_id"] == "IMD_BBSR"
    assert second["station_id"] == "IMD_CTC"
    assert second["station_count"] == 5

    # Newly polled single-row station must compute valid health without crashing
    c_hl, _, b_hl, _ = dispatch_request(service, "GET", "/stations/IMD_CTC/health")
    assert c_hl == 200
    hl = json.loads(b_hl.decode("utf-8"), parse_constant=_reject_nonfinite_json)
    assert hl["station_id"] == "IMD_CTC"
    assert hl["overall_status"] == "HEALTHY"
    assert hl["overall_score"] >= 85.0

    c_ui, _, b_ui, _ = dispatch_request(service, "GET", "/")
    assert c_ui == 200
    html = b_ui.decode("utf-8")
    assert "preferredStationId" in html
    assert "onPublicClusterChange" in html
    assert "pubStationIdx" in html


def test_cloud_healthz_and_head_requests(tmp_path: Path) -> None:
    """Verify /healthz and HEAD requests return 200 OK for cloud load balancers."""
    idx = pd.date_range("2025-07-01T00:00:00+00:00", periods=240, freq="1h", tz="UTC")
    hrs = np.arange(240, dtype=float)
    base_df = pd.DataFrame(
        {
            "time": [ts.isoformat() for ts in idx],
            "station": ["10637"] * 240,
            "temp": 22.0 + 4.0 * np.sin(2.0 * np.pi * hrs / 24.0),
            "pres": 1013.0 + 1.5 * np.cos(2.0 * np.pi * hrs / 24.0),
            "rhum": 60.0 - 8.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        }
    )
    detector = SkyGuardDetector().fit(base_df)
    repo = SkyGuardRepository(tmp_path / "healthz.db")
    service = SkyGuardService(detector=detector, repository=repo)

    c1, _, b1, _ = dispatch_request(service, "GET", "/healthz")
    assert c1 == 200
    assert json.loads(b1.decode("utf-8"))["status"] == "ok"

    c2, _, _, _ = dispatch_request(service, "HEAD", "/")
    assert c2 == 200

    c3, _, _, _ = dispatch_request(service, "HEAD", "/healthz")
    assert c3 == 200


def test_model_cache_roundtrip_and_version_guard(tmp_path: Path) -> None:
    """Verify SkyGuardDetector joblib cache roundtrip and version mismatch fallback."""
    import joblib

    idx = pd.date_range("2025-07-01T00:00:00+00:00", periods=240, freq="1h", tz="UTC")
    hrs = np.arange(240, dtype=float)
    base_df = pd.DataFrame(
        {
            "time": [ts.isoformat() for ts in idx],
            "station": ["10637"] * 240,
            "temp": 22.0 + 4.0 * np.sin(2.0 * np.pi * hrs / 24.0),
            "pres": 1013.0 + 1.5 * np.cos(2.0 * np.pi * hrs / 24.0),
            "rhum": 60.0 - 8.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        }
    )
    det = SkyGuardDetector().fit(base_df)
    cache_file = tmp_path / "model.joblib"
    det.save_model_cache(cache_file)
    assert cache_file.exists()

    loaded = SkyGuardDetector.load_model_cache(cache_file)
    assert loaded is not None and loaded.is_fitted
    p1 = det.predict_dataframe(base_df.tail(24), compute_shap=False)
    p2 = loaded.predict_dataframe(base_df.tail(24), compute_shap=False)
    assert np.allclose(p1["anomaly_score"], p2["anomaly_score"])

    # Corrupt/mismatch version guard must return None cleanly
    bad_file = tmp_path / "bad.joblib"
    joblib.dump({"sklearn_version": "0.0.0", "model_version": "old", "detector": det}, bad_file)
    assert SkyGuardDetector.load_model_cache(bad_file) is None



def test_public_weather_offline_relay_and_ui_stream_guards(tmp_path: Path) -> None:
    """Verify offline public-stream fallback, fault injection cycling, and UI race guards."""
    from typing import Any

    from skyguard.public_weather import fetch_live_weather_network

    def _failing_opener(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("Simulated upstream rate-limit or network outage")

    net = fetch_live_weather_network(
        cluster_id="bhubaneswar_cyclone",
        opener=_failing_opener,
        allow_local_fallback=True,
    )
    assert net["provider"] == "Local Synoptic Relay (API offline fallback)"
    assert net["station_count"] == 5
    stations = net["stations"]
    assert len(stations) == 5
    assert stations[0]["station_id"] == "IMD_BBSR"
    assert "nbr_temp_median" in net["target_payload"]

    idx = pd.date_range("2025-07-01T00:00:00+00:00", periods=240, freq="1h", tz="UTC")
    hrs = np.arange(240, dtype=float)
    base_df = pd.DataFrame(
        {
            "time": [ts.isoformat() for ts in idx],
            "station": ["10637"] * 240,
            "temp": 28.0 + 4.0 * np.sin(2.0 * np.pi * hrs / 24.0),
            "pres": 1009.0 + 1.5 * np.cos(2.0 * np.pi * hrs / 24.0),
            "rhum": 55.0 - 8.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        }
    )
    det = SkyGuardDetector().fit(base_df)
    repo = SkyGuardRepository(tmp_path / "relay.db")
    service = SkyGuardService(detector=det, repository=repo)

    poll_res = service.poll_public_weather(
        cluster_id="delhi_heatwave",
        inject_fault=True,
        station_index=1,
        allow_local_fallback=True,
        opener=_failing_opener,
    )
    assert poll_res["station_id"] == "IMD_PAL"
    assert poll_res["is_anomaly"] is True
    assert poll_res["provider"] == "Local Synoptic Relay (API offline fallback)"

    code, ctype, html_bytes, _ = dispatch_request(service, "GET", "/")
    assert code == 200
    assert "text/html" in ctype
    html = html_bytes.decode("utf-8")
    for token in (
        "pubInFlight",
        "scheduleNextStreamTick",
        "refreshLiveStreamState",
        "renderHealthCharts",
        "healthChartsDirty",
        "safeJson",
        "applyStationHealthUi",
        "alertsCountBadge",
        "resetAlertFilters",
        "Show all alerts",
        "fmtVal",
    ):
        assert token in html



def test_seeded_csv_alerts_single_quoted_affected_parameters_and_no_store_html(tmp_path: Path) -> None:
    """Verify CSV-seeded alerts with Python repr lists never crash GET /alerts (HTTP 500) and HTML disables caching."""
    import sqlite3

    root = Path(__file__).resolve().parent.parent
    seed_csv = root / "outputs" / "skyguard_predictions_2025_h2.csv"
    assert seed_csv.exists(), "Seed benchmark predictions CSV must exist for cloud startup"

    pred_df = pd.read_csv(seed_csv)
    repo = SkyGuardRepository(tmp_path / "seeded_cloud.db")
    repo.save_raw_observations(pred_df, source_name="aws_anomaly_benchmark_2025.csv")
    inserted = repo.save_detection_results(pred_df, model_version="skyguard-hybrid-1.1.0")
    assert inserted > 0

    high_new = repo.query_alerts(severity="high", status="new", limit=50)
    assert len(high_new) > 0
    assert all(isinstance(rec.affected_parameters, list) for rec in high_new)

    # Also verify legacy pre-existing DB rows with Python repr strings decode cleanly
    with sqlite3.connect(tmp_path / "seeded_cloud.db") as conn:
        conn.execute(
            "UPDATE alerts SET affected_parameters = ? WHERE alert_id = ?",
            ("['temperature_c', 'pressure_hpa']", high_new[0].alert_id),
        )
    recovered = repo.query_alerts(severity="high", status="new", limit=5)
    assert recovered[0].affected_parameters == ["temperature_c", "pressure_hpa"]

    # Verify HTTP GET /alerts returns 200 and GET / sends Cache-Control: no-store
    clean_df = _canonical_df("10637", 240).rename(
        columns={
            "timestamp": "time",
            "station_id": "station",
            "temperature_c": "temp",
            "pressure_hpa": "pres",
            "relative_humidity_pct": "rhum",
        }
    )
    det = SkyGuardDetector().fit(clean_df)
    svc = SkyGuardService(detector=det, repository=repo)

    c_alerts, _, b_alerts, h_alerts = dispatch_request(svc, "GET", "/alerts?severity=high&status=new&limit=50")
    assert c_alerts == 200
    parsed_alerts = json.loads(b_alerts.decode("utf-8"))
    assert len(parsed_alerts["alerts"]) > 0
    assert h_alerts.get("Cache-Control") == "no-store"

    c_root, _, b_root, h_root = dispatch_request(svc, "GET", "/")
    assert c_root == 200
    assert h_root.get("Cache-Control") == "no-store"
    root_html = b_root.decode("utf-8")
    for token in (
        "liveStreamChart",
        "liveEventsBody",
        "fltScope",
        "pushLiveStreamEvent",
        "renderLiveStreamPanel",
        "cleanSensorValue",
        "clearPlotlyPlaceholder",
        "_skyguardRightAxisHooked",
        "plotly_restyle",
        "yaxis3.anchor",
        "yanchor: 'bottom'",
    ):
        assert token in root_html

    # Before live fault, live_only=1 excludes 2025 benchmark archive rows
    c_live0, _, b_live0, _ = dispatch_request(svc, "GET", "/alerts?live_only=1")
    assert c_live0 == 200 and json.loads(b_live0.decode("utf-8"))["alerts"] == []

    # Live observation anomaly must sort above seeded 2025 archive alerts even with an older timestamp
    c_post, _, b_post, _ = dispatch_request(
        svc,
        "POST",
        "/observations",
        json.dumps(
            {
                "timestamp": "2024-01-01T00:00:00Z",
                "station_id": "LIVE_STATION_01",
                "temperature_c": 57.5,
                "pressure_hpa": 988.0,
                "relative_humidity_pct": 95.0,
            }
        ).encode("utf-8"),
    )
    assert c_post == 200 and json.loads(b_post.decode("utf-8"))["is_anomaly"] is True

    c_top, _, b_top, _ = dispatch_request(svc, "GET", "/alerts?limit=5")
    assert c_top == 200
    top_alerts = json.loads(b_top.decode("utf-8"))["alerts"]
    assert top_alerts[0]["station_id"] == "LIVE_STATION_01"

    c_live1, _, b_live1, _ = dispatch_request(svc, "GET", "/alerts?live_only=1")
    assert c_live1 == 200
    live_rows = json.loads(b_live1.decode("utf-8"))["alerts"]
    assert len(live_rows) == 1 and live_rows[0]["station_id"] == "LIVE_STATION_01"

    # Verify /observations returns IEEE Conformal/GLR metadata and /alerts/export respects time bounds
    post_payload = json.loads(b_post.decode("utf-8"))
    assert "conformal_p_value" in post_payload
    assert "imputed_uncertainty_ci95" in post_payload
    assert "kf_glr_score" in post_payload
    assert "adaptive_sampling_mode" in post_payload

    c_exp, _, b_exp, _ = dispatch_request(
        svc,
        "GET",
        "/alerts/export?start_time=2023-12-31T00:00:00Z&end_time=2024-01-02T00:00:00Z",
    )
    assert c_exp == 200
    exp_text = b_exp.decode("utf-8")
    assert "LIVE_STATION_01" in exp_text
    assert "10637" not in exp_text

    # Verify Web UI exposes new Conformal/GLR and Kalman-Wiener RUL tokens
    assert "Conformal p=" in root_html
    assert "Kalman-Wiener Est. RUL:" in root_html
