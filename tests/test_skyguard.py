"""Automated unit and integration tests for SkyGuard AI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from skyguard.anomaly_injector import inject_benchmark_anomalies
from skyguard.config import CORE_PARAMETERS, RootCause, Severity
from skyguard.dashboard import build_dashboard
from skyguard.data_loader import build_aligned_station_frame, load_aws_network
from skyguard.detector import SkyGuardDetector
from skyguard.edge_export import export_esp32_edge_model
from skyguard.features import FEATURE_COLUMNS, compute_dew_point_c, extract_features
from skyguard.lstm_autoencoder import LSTMAutoencoder
from skyguard.preprocessing import DataPreprocessor
from skyguard.streaming import RealTimeStreamEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"


def _make_synthetic_clean_aws(n_hours: int = 360) -> pd.DataFrame:
    """Create a deterministic, physically realistic clean AWS dataframe for fast unit tests."""
    rng = np.random.default_rng(7)
    times = pd.date_range("2025-05-01 00:00:00+00:00", periods=n_hours, freq="1h", tz="UTC")
    hrs = np.arange(n_hours, dtype=float)
    temp = 15.0 + 6.0 * np.sin(2 * np.pi * hrs / 24.0 - 1.2) + rng.normal(0.0, 0.2, n_hours)
    pres = 1015.0 + 4.0 * np.sin(2 * np.pi * hrs / 120.0) + rng.normal(0.0, 0.15, n_hours)
    rhum = np.clip(65.0 - 18.0 * np.sin(2 * np.pi * hrs / 24.0 - 1.2) + rng.normal(0.0, 1.0, n_hours), 20.0, 98.0)

    return pd.DataFrame(
        {
            "time": times,
            "station": "TEST01",
            "temp": np.round(temp, 1),
            "pres": np.round(pres, 1),
            "rhum": np.round(rhum, 1),
            "nbr_temp_median": np.round(temp + rng.normal(0.0, 0.25, n_hours), 2),
            "nbr_temp_std": np.full(n_hours, 0.5),
            "nbr_temp_count": np.full(n_hours, 4),
            "nbr_pres_median": np.round(pres + rng.normal(0.0, 0.2, n_hours), 2),
            "nbr_pres_std": np.full(n_hours, 0.4),
            "nbr_pres_count": np.full(n_hours, 4),
            "nbr_rhum_median": np.round(np.clip(rhum + rng.normal(0.0, 1.5, n_hours), 15.0, 99.0), 2),
            "nbr_rhum_std": np.full(n_hours, 2.0),
            "nbr_rhum_count": np.full(n_hours, 4),
        }
    )


def test_real_meteostat_dataset_loads() -> None:
    network_df, meta_df = load_aws_network(DATASET_DIR)
    assert len(meta_df) == 5
    assert set(CORE_PARAMETERS).issubset(network_df.columns)
    aligned = build_aligned_station_frame(network_df, meta_df, target_station="10637")
    assert len(aligned) == 8760
    assert aligned["temp"].isna().sum() == 0
    assert "nbr_temp_median" in aligned.columns


def test_feature_extraction_physics_and_flags() -> None:
    df = _make_synthetic_clean_aws(120)
    # Inject sentinel, frozen streak, and impossible dew point
    df.loc[10, "temp"] = -999.9
    df.loc[20:28, "pres"] = 1012.3
    df.loc[40, "temp"] = 39.0
    df.loc[40, "rhum"] = 97.0

    feats = extract_features(df)
    assert list(feats.columns) == list(FEATURE_COLUMNS)
    assert not feats.isna().any().any()
    assert feats.loc[10, "sentinel_flag"] == 1.0
    assert feats.loc[28, "pres_frozen_streak"] >= 8
    assert feats.loc[40, "dew_point_flag"] == 1.0
    td = compute_dew_point_c(pd.Series([20.0]), pd.Series([50.0])).iloc[0]
    assert 8.5 < td < 10.0


def test_anomaly_injector_categories() -> None:
    clean = _make_synthetic_clean_aws(2200)
    bench, summary = inject_benchmark_anomalies(clean, seed=42)
    assert summary.total_rows == 2200
    assert summary.anomalous_rows > 0
    assert summary.genuine_event_rows > 0
    we_rows = bench[bench["true_root_cause"] == RootCause.GENUINE_WEATHER_EVENT.value]
    assert (we_rows["is_anomaly"] == 0).all()
    assert bench["episode_id"].str.contains("PROMPT", na=False).any()


def test_detector_end_to_end_cases(tmp_path: Path) -> None:
    clean_train = _make_synthetic_clean_aws(400)
    detector = SkyGuardDetector().fit(clean_train)

    test_df = _make_synthetic_clean_aws(120)
    # 1. Prompt 55 C + high RH + abnormal pressure while neighbors are normal
    test_df.loc[50, "temp"] = 55.0
    test_df.loc[50, "rhum"] = 96.0
    test_df.loc[50, "pres"] = float(test_df.loc[50, "nbr_pres_median"]) - 18.0

    # 2. Communication error (NaN)
    test_df.loc[65, "temp"] = np.nan

    # 3. Frozen sensor (10h stuck while neighbors evolve)
    stuck_t = float(test_df.loc[75, "temp"])
    test_df.loc[75:84, "temp"] = stuck_t
    test_df.loc[75:84, "nbr_temp_median"] = np.linspace(12.0, 21.0, 10)

    # 4. Multivariate thermodynamic fault
    test_df.loc[95, "temp"] = 39.5
    test_df.loc[95, "rhum"] = 96.0

    # 5. Genuine synchronized storm front (should NOT raise anomaly alert)
    for k, (dt, dp, dr) in enumerate([(-2.0, -3.0, 8.0), (-5.5, -8.0, 18.0), (-6.5, -9.5, 22.0)]):
        idx = 105 + k
        test_df.loc[idx, "temp"] = float(test_df.loc[idx, "temp"]) + dt
        test_df.loc[idx, "pres"] = float(test_df.loc[idx, "pres"]) + dp
        test_df.loc[idx, "rhum"] = float(np.clip(test_df.loc[idx, "rhum"] + dr, 10.0, 100.0))
        test_df.loc[idx, "nbr_temp_median"] = float(test_df.loc[idx, "temp"]) + 0.2
        test_df.loc[idx, "nbr_pres_median"] = float(test_df.loc[idx, "pres"]) - 0.1
        test_df.loc[idx, "nbr_rhum_median"] = float(test_df.loc[idx, "rhum"]) - 1.0

    pred = detector.predict_dataframe(test_df, compute_shap=True)

    assert bool(pred.loc[50, "is_anomaly_pred"]) is True
    assert pred.loc[50, "severity"] == Severity.CRITICAL.value
    assert pred.loc[50, "root_cause_pred"] == RootCause.SENSOR_SPIKE.value
    assert len(pred.loc[50, "shap_explanation"]) > 10
    assert 5.0 <= float(pred.loc[50, "imputed_temp"]) <= 30.0

    assert bool(pred.loc[65, "is_anomaly_pred"]) is True
    assert pred.loc[65, "root_cause_pred"] == RootCause.COMMUNICATION_ERROR.value

    assert bool(pred.loc[84, "is_anomaly_pred"]) is True
    assert pred.loc[84, "root_cause_pred"] == RootCause.FROZEN_SENSOR.value

    assert bool(pred.loc[95, "is_anomaly_pred"]) is True
    assert pred.loc[95, "root_cause_pred"] == RootCause.MULTIVARIATE_FAULT.value

    assert bool(pred.loc[107, "is_anomaly_pred"]) is False
    assert "iso_score" in pred.columns
    assert "lstm_score" in pred.columns
    assert "lstm_recon_mse" in pred.columns
    assert float(pred.loc[50, "lstm_recon_mse"]) > float(pred.loc[10, "lstm_recon_mse"])

    health = detector.assess_sensor_health(pred, station_id="TEST01", window_hours=120)
    assert 0.0 <= health.overall_score <= 100.0

    html_path = build_dashboard(
        pred,
        health,
        detector,
        metrics={"precision": 0.9, "recall": 0.85, "f1": 0.87, "weather_false_alarms": 0.0},
        output_html=tmp_path / "dash.html",
    )
    assert html_path.exists()
    assert html_path.stat().st_size > 1000


def test_streaming_engine_and_esp32_export(tmp_path: Path) -> None:
    clean_train = _make_synthetic_clean_aws(300)
    detector = SkyGuardDetector().fit(clean_train)
    engine = RealTimeStreamEngine(detector, window_hours=48)
    engine.warm_up(clean_train.tail(48))

    res, stats = engine.stream_dataframe(clean_train.tail(10), compute_shap_on_alert=True)
    assert len(res) == 10
    assert stats.total_processed == 10
    assert stats.mean_latency_ms >= 0.0

    edge = export_esp32_edge_model(
        clean_train,
        output_header_path=tmp_path / "skyguard_esp32_model.h",
        sketch_path=tmp_path / "esp32_skyguard.ino",
    )
    assert edge.header_path.exists()
    assert edge.sketch_path is not None and edge.sketch_path.exists()
    header_txt = edge.header_path.read_text(encoding="utf-8")
    assert "skyguard_predict" in header_txt
    assert "SkyGuardEdgeFeatures" in header_txt
    assert edge.node_count > 1
    assert edge.edge_binary_f1 >= 0.70


def test_preprocessor_and_lstm_autoencoder() -> None:
    clean = _make_synthetic_clean_aws(240)
    prep = DataPreprocessor().clean_and_encode_time(clean)
    assert list(prep.time_features.columns) == ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]

    ae = LSTMAutoencoder(
        seq_len=16,
        hidden_dim=8,
        latent_dim=4,
        epochs=15,
        batch_size=32,
        early_stopping_patience=4,
        lr_patience=2,
        use_attention=True,
    ).fit(clean)
    assert len(ae.loss_history) == len(ae.val_loss_history) == len(ae.lr_history)
    assert ae.best_epoch >= 1
    assert ae.loss_history[-1] <= ae.loss_history[0]

    spiked = clean.copy()
    spiked.loc[120, "temp"] = 55.0
    spiked.loc[120, "rhum"] = 98.0
    res = ae.score(spiked)
    assert float(res.recon_mse[120]) > float(np.median(res.recon_mse))
    assert res.attention_weights is not None
    assert res.attention_weights.shape == (len(spiked), 16)
    assert np.allclose(res.attention_weights.sum(axis=1), 1.0, atol=1e-5)


def test_lstm_attention_bptt_gradient_check_and_early_stop() -> None:
    """Finite-difference gradient verification for attention + LSTM BPTT, plus early stop trigger."""
    rng = np.random.default_rng(123)
    ae = LSTMAutoencoder(seq_len=6, hidden_dim=4, latent_dim=3, use_attention=True, random_state=7)
    xb = rng.normal(0.0, 1.0, (3, 6, 5))

    recon, cache = ae._forward_batch(xb)
    _, grads = ae._backward_batch(xb, recon, cache)
    grad_map = {gname: gdict for gname, _, gdict in grads}

    eps = 1e-5
    for gname, pdict, pname in (
        ("enc", ae.encoder.params, "Wx"),
        ("dec", ae.decoder.params, "Wx"),
        ("proj", ae.proj_params, "Wa"),
        ("proj", ae.proj_params, "Wz"),
    ):
        param = pdict[pname]
        analytical = grad_map[gname][pname][0, 0]
        orig = param[0, 0]
        param[0, 0] = orig + eps
        r_plus, _ = ae._forward_batch(xb)
        loss_plus = float(np.mean((r_plus - xb) ** 2))
        param[0, 0] = orig - eps
        r_minus, _ = ae._forward_batch(xb)
        loss_minus = float(np.mean((r_minus - xb) ** 2))
        param[0, 0] = orig
        numerical = (loss_plus - loss_minus) / (2.0 * eps)
        assert abs(analytical - numerical) < 1e-5

    # Verify early stopping & LR decay trigger on tiny lr / strict patience
    clean = _make_synthetic_clean_aws(200)
    ae_es = LSTMAutoencoder(
        seq_len=8,
        hidden_dim=6,
        latent_dim=3,
        epochs=20,
        learning_rate=1e-6,
        min_delta=0.1,
        early_stopping_patience=3,
        lr_patience=1,
        lr_decay_factor=0.5,
        min_lr=1e-7,
    ).fit(clean)
    assert ae_es.stopped_early is True
    assert len(ae_es.loss_history) == 4
    assert ae_es.lr_history[-1] < ae_es.lr_history[0]
