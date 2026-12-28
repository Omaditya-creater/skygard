"""Hybrid Physics + ML + Spatial Anomaly Detector, Imputer, and Sensor Health Monitor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.preprocessing import StandardScaler

from skyguard.config import (
    CANONICAL_PARAMETER_NAMES,
    CORE_PARAMETERS,
    MODEL_VERSION,
    CanonicalCategory,
    DetectorConfig,
    HealthStatus,
    PhysicsBounds,
    RootCause,
    Severity,
    to_canonical_category,
)
from skyguard.explainer import FeatureContribution, SkyGuardExplainer
from skyguard.features import (
    BASE_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    compute_dew_point_c,
    extract_features,
)
from skyguard.lstm_autoencoder import LSTMAutoencoder
from skyguard.preprocessing import DataPreprocessor

SUBSPACE_ISO_COLUMNS: tuple[str, ...] = (
    "temp_spatial_diff",
    "pres_spatial_diff",
    "rhum_spatial_diff",
    "dew_point_spatial_diff",
    "rhum_phys_residual",
    "temp_ewma_diff",
    "pres_ewma_diff",
    "rhum_ewma_diff",
    "temp_cusum",
    "pres_cusum",
    "rhum_cusum",
    "temp_var_ratio_6h",
    "pres_var_ratio_6h",
    "rhum_var_ratio_6h",
    "temp_glr_stat",
    "pres_glr_stat",
    "rhum_glr_stat",
    "graph_laplacian_temp_z",
)


@dataclass(frozen=True)
class DetectionResult:
    """Structured prediction for a single AWS observation."""

    timestamp: str
    station: str
    temp: float | None
    pres: float | None
    rhum: float | None
    is_anomaly: bool
    anomaly_score: float
    confidence: float
    severity: Severity
    root_cause: RootCause
    reason: str
    shap_explanation: str
    top_features: tuple[FeatureContribution, ...]
    imputed_temp: float
    imputed_pres: float
    imputed_rhum: float
    probable_category: CanonicalCategory = CanonicalCategory.NORMAL
    affected_parameters: tuple[str, ...] = ()
    model_version: str = MODEL_VERSION
    pres_roc_3h: float = 0.0
    temp_roc_1h: float = 0.0
    conformal_p_value: float = 1.0
    imputed_temp_ci95: float = 1.5
    imputed_pres_ci95: float = 1.0
    imputed_rhum_ci95: float = 8.0
    kf_glr_score: float = 0.0
    adaptive_sampling_mode: str = "SPARSE_NORMAL"


@dataclass(frozen=True)
class SensorHealthReport:
    """Per-parameter and station-level predictive maintenance summary."""

    station: str
    overall_status: HealthStatus
    overall_score: float
    parameter_scores: dict[str, float]
    parameter_statuses: dict[str, HealthStatus]
    drift_estimates: dict[str, float]
    anomaly_rate_pct: float
    maintenance_actions: tuple[str, ...]
    estimated_rul_hours: dict[str, float | None] | None = None
    min_rul_hours: float | None = None
    adaptive_sampling_mode: str = "SPARSE_NORMAL"


def _synthesize_training_faults(clean_df: pd.DataFrame, seed: int = 101) -> pd.DataFrame:
    """Generate diverse labeled fault examples from clean AWS data of any length >= 200."""
    rng = np.random.default_rng(seed)
    df = clean_df.copy().reset_index(drop=True)
    for col in CORE_PARAMETERS:
        df[col] = df[col].astype(float)
        nbr_col = f"nbr_{col}_median"
        if nbr_col in df.columns:
            df[nbr_col] = df[nbr_col].astype(float)

    df["is_anomaly"] = 0
    df["true_root_cause"] = RootCause.NORMAL.value

    n = len(df)
    if n < 200:
        raise ValueError("Need at least 200 rows to synthesize training faults.")

    occupied = np.zeros(n, dtype=bool)
    occupied[: min(60, n // 5)] = True

    def _alloc(length: int) -> int | None:
        for _ in range(250):
            start = int(rng.integers(min(60, n // 5), max(min(61, n // 5), n - length - 10)))
            if not occupied[max(0, start - 6) : min(n, start + length + 6)].any():
                occupied[start : start + length] = True
                return start
        return None

    scale = max(1, n // 1500)

    # Spikes
    for i in range(6 * scale):
        idx = _alloc(1)
        if idx is None:
            continue
        p = CORE_PARAMETERS[i % 3]
        if p == "temp":
            df.loc[idx, "temp"] = round(float(df.loc[idx, "temp"]) + float(rng.choice([-1, 1]) * rng.uniform(14, 28)), 1)
        elif p == "pres":
            df.loc[idx, "pres"] = round(float(df.loc[idx, "pres"]) + float(rng.choice([-1, 1]) * rng.uniform(12, 24)), 1)
        else:
            df.loc[idx, "rhum"] = 4.0 if float(df.loc[idx, "rhum"]) > 55.0 else 100.0
        df.loc[idx, "is_anomaly"] = 1
        df.loc[idx, "true_root_cause"] = RootCause.SENSOR_SPIKE.value

    # Frozen sensors
    for i in range(3 * scale):
        dur = 10
        idx = _alloc(dur)
        if idx is None:
            continue
        mode = i % 3
        t0, p0, r0 = float(df.loc[idx, "temp"]), float(df.loc[idx, "pres"]), float(df.loc[idx, "rhum"])
        for off in range(dur):
            if mode in (0, 2):
                df.loc[idx + off, "temp"] = t0
            if mode in (1, 2):
                df.loc[idx + off, "pres"] = p0
            if mode == 2:
                df.loc[idx + off, "rhum"] = r0
            if off >= 5:
                df.loc[idx + off, "is_anomaly"] = 1
                df.loc[idx + off, "true_root_cause"] = RootCause.FROZEN_SENSOR.value

    # Calibration drift (linear + step-break ramps per Bandaru 2023 & Sivakumar 2026)
    for i in range(2 * scale):
        dur = min(60, max(28, n // 12))
        idx = _alloc(dur)
        if idx is None:
            continue
        p = CORE_PARAMETERS[i % 3]
        max_bias = {"temp": 5.2, "pres": -8.0, "rhum": 21.0}[p]
        is_step_break = i % 2 == 1 and scale >= 2
        for off in range(dur):
            frac = 0.68 if (is_step_break and off >= dur // 2) else ((off + 1) / dur)
            base_v = df.loc[idx + off, p]
            if pd.isna(base_v):
                continue
            val = float(base_v) + max_bias * frac
            if p == "rhum":
                val = float(np.clip(val, 1.0, 100.0))
            df.loc[idx + off, p] = round(val, 1)
            if frac >= 0.46:
                df.loc[idx + off, "is_anomaly"] = 1
                df.loc[idx + off, "true_root_cause"] = RootCause.CALIBRATION_DRIFT.value

    # Communication errors
    sentinels = (-999.9, 9999.0, -99.9)
    for i in range(4 * scale):
        idx = _alloc(2)
        if idx is None:
            continue
        for off in range(2):
            if i % 2 == 0:
                df.loc[idx + off, CORE_PARAMETERS[i % 3]] = np.nan
            else:
                sv = sentinels[i % len(sentinels)]
                df.loc[idx + off, "temp"] = sv
                df.loc[idx + off, "rhum"] = sv
            df.loc[idx + off, "is_anomaly"] = 1
            df.loc[idx + off, "true_root_cause"] = RootCause.COMMUNICATION_ERROR.value

    # Multivariate faults
    for i in range(4 * scale):
        idx = _alloc(2)
        if idx is None:
            continue
        for off in range(2):
            t_cur_v = df.loc[idx + off, "temp"]
            r_cur_v = df.loc[idx + off, "rhum"]
            p_cur_v = df.loc[idx + off, "pres"]
            if i % 2 == 0 or pd.isna(t_cur_v) or pd.isna(r_cur_v) or pd.isna(p_cur_v):
                df.loc[idx + off, "temp"] = 39.5
                df.loc[idx + off, "rhum"] = 96.0
            else:
                df.loc[idx + off, "temp"] = round(float(t_cur_v) + 8.5, 1)
                df.loc[idx + off, "rhum"] = round(min(99.0, float(r_cur_v) + 30.0), 1)
                df.loc[idx + off, "pres"] = round(float(p_cur_v) - 6.0, 1)
            df.loc[idx + off, "is_anomaly"] = 1
            df.loc[idx + off, "true_root_cause"] = RootCause.MULTIVARIATE_FAULT.value

    # Genuine weather events (negative controls with is_anomaly = 0)
    for _ in range(2 * scale):
        idx = _alloc(6)
        if idx is None:
            continue
        for off, (dt, dp, dr) in enumerate(
            [(-2.0, -3.0, 8.0), (-5.0, -7.0, 18.0), (-6.5, -9.0, 22.0), (-5.5, -7.0, 16.0), (-3.5, -4.0, 10.0), (-2.0, -1.5, 5.0)]
        ):
            r = idx + off
            if pd.isna(df.loc[r, "temp"]) or pd.isna(df.loc[r, "pres"]) or pd.isna(df.loc[r, "rhum"]):
                continue
            nt = round(float(df.loc[r, "temp"]) + dt, 1)
            np_ = round(float(df.loc[r, "pres"]) + dp, 1)
            nr = round(float(np.clip(float(df.loc[r, "rhum"]) + dr, 5.0, 100.0)), 1)
            df.loc[r, "temp"] = nt
            df.loc[r, "pres"] = np_
            df.loc[r, "rhum"] = nr
            if "nbr_temp_median" in df.columns:
                df.loc[r, "nbr_temp_median"] = nt + float(rng.normal(0.0, 0.3))
                df.loc[r, "nbr_pres_median"] = np_ + float(rng.normal(0.0, 0.25))
                df.loc[r, "nbr_rhum_median"] = float(np.clip(nr + rng.normal(0.0, 1.5), 5.0, 100.0))

    # Saturated nocturnal calm plateaus across all peers (negative control for FROZEN_SENSOR precision)
    for _ in range(2 * scale):
        dur = 8
        idx = _alloc(dur)
        if idx is None:
            continue
        base_t = df.loc[idx, "temp"]
        base_p = df.loc[idx, "pres"]
        if pd.isna(base_t) or pd.isna(base_p):
            continue
        t_flat = round(float(base_t), 1)
        p_flat = round(float(base_p), 1)
        for off in range(dur):
            r = idx + off
            df.loc[r, "temp"] = t_flat
            df.loc[r, "pres"] = p_flat
            df.loc[r, "rhum"] = 98.0
            if "nbr_temp_median" in df.columns:
                df.loc[r, "nbr_temp_median"] = t_flat + float(rng.normal(0.0, 0.08))
                df.loc[r, "nbr_pres_median"] = p_flat + float(rng.normal(0.0, 0.06))
                df.loc[r, "nbr_rhum_median"] = 97.5 + float(rng.normal(0.0, 0.5))

    return df


class SkyGuardDetector:
    """Hybrid Physics + IsolationForest + GBDT/RF + LSTM-AE + SHAP + Imputer AWS detector."""

    def __init__(
        self,
        bounds: PhysicsBounds | None = None,
        config: DetectorConfig | None = None,
    ) -> None:
        self.bounds = bounds or PhysicsBounds()
        self.config = config or DetectorConfig()

        self.preprocessor = DataPreprocessor(self.config)
        self.subspace_scaler = StandardScaler()
        self.iso_forest = IsolationForest(
            n_estimators=160,
            max_samples=512,
            contamination=self.config.isolation_contamination,
            random_state=self.config.random_state,
        )
        self.iso_subspace = IsolationForest(
            n_estimators=120,
            max_samples=512,
            contamination=self.config.isolation_contamination,
            random_state=self.config.random_state + 1,
        )
        self.lstm_ae = LSTMAutoencoder(random_state=self.config.random_state)
        self.fault_clf = RandomForestClassifier(
            n_estimators=180,
            max_depth=14,
            max_features="sqrt",
            min_samples_leaf=2,
            oob_score=True,
            class_weight="balanced",
            random_state=self.config.random_state,
            n_jobs=1,
        )
        self.fault_gbdt = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            class_weight="balanced",
            random_state=self.config.random_state,
        )
        self.cause_clf = RandomForestClassifier(
            n_estimators=180,
            max_depth=14,
            max_features="sqrt",
            min_samples_leaf=2,
            oob_score=True,
            class_weight="balanced",
            random_state=self.config.random_state,
            n_jobs=1,
        )

        self._iso_low: float = -0.15
        self._iso_high: float = 0.25
        self._sub_iso_low: float = -0.15
        self._sub_iso_high: float = 0.25
        self._spatial_baseline_offset: dict[str, float] = {p: 0.0 for p in CORE_PARAMETERS}
        self._spatial_imputers: dict[str, HistGradientBoostingRegressor] = {}
        self._temporal_imputers: dict[str, HistGradientBoostingRegressor] = {}
        self._td_spatial_imputer: HistGradientBoostingRegressor | None = None
        self._cal_scores: np.ndarray = np.array([0.05, 0.15, 0.25, 0.35], dtype=float)
        self._cal_impute_q95: dict[str, float] = {"temp": 1.8, "pres": 0.8, "rhum": 9.0}
        self.explainer: SkyGuardExplainer | None = None
        self.is_fitted: bool = False

    def save_model_cache(self, cache_path: Path) -> None:
        """Persist fitted detector tagged with scikit-learn and model versions for fast boot."""
        import joblib
        import sklearn

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sklearn_version": str(sklearn.__version__),
            "model_version": MODEL_VERSION,
            "detector": self,
        }
        joblib.dump(payload, cache_path, compress=3)

    @classmethod
    def load_model_cache(cls, cache_path: Path) -> SkyGuardDetector | None:
        """Load cached detector if file exists and matches runtime scikit-learn & model version."""
        if not cache_path.exists():
            return None
        try:
            import joblib
            import sklearn

            payload = joblib.load(cache_path)
            det = payload.get("detector") if isinstance(payload, dict) else None
            if (
                isinstance(payload, dict)
                and payload.get("sklearn_version") == str(sklearn.__version__)
                and payload.get("model_version") == MODEL_VERSION
                and isinstance(det, cls)
                and det.is_fitted
            ):
                return det
        except Exception:  # noqa: BLE001
            return None
        return None

    def fit(self, clean_train_df: pd.DataFrame) -> SkyGuardDetector:
        """Fit full+subspace iForest, LSTM-AE, OOB-RF + GBDT, TreeSHAP, and residual imputers."""
        clean = clean_train_df.copy().reset_index(drop=True)
        raw_base_feats = extract_features(clean, self.bounds, self.config)

        # Learn natural station-to-neighbor microclimate baseline offsets (Hurst 2025)
        for p in CORE_PARAMETERS:
            self._spatial_baseline_offset[p] = float(raw_base_feats[f"{p}_spatial_diff"].median())

        clean_base_feats = extract_features(
            clean, self.bounds, self.config, spatial_offsets=self._spatial_baseline_offset
        )

        # 1. Stage 3a: Unsupervised Full + Residual-Subspace Isolation Forests (Liu 2008)
        n_clean = len(clean_base_feats)
        psi = min(512, max(16, n_clean))
        self.iso_forest.set_params(max_samples=psi)
        self.iso_subspace.set_params(max_samples=psi)

        x_clean_scaled = self.preprocessor.fit_scaler(clean_base_feats[list(BASE_FEATURE_COLUMNS)])
        self.iso_forest.fit(x_clean_scaled)
        raw_scores = self.iso_forest.decision_function(x_clean_scaled)
        self._iso_low = float(np.quantile(raw_scores, 0.005))
        self._iso_high = float(np.quantile(raw_scores, 0.95))

        x_sub_scaled = self.subspace_scaler.fit_transform(clean_base_feats[list(SUBSPACE_ISO_COLUMNS)])
        self.iso_subspace.fit(x_sub_scaled)
        sub_scores = self.iso_subspace.decision_function(x_sub_scaled)
        self._sub_iso_low = float(np.quantile(sub_scores, 0.005))
        self._sub_iso_high = float(np.quantile(sub_scores, 0.95))

        # 2. Stage 3b: Reverse-target Attention LSTM Autoencoder + Mahalanobis covariance
        self.lstm_ae.fit(clean)

        # 3. Synthesize labeled fault + genuine weather episodes for RF + GBDT + SHAP
        synth_a = _synthesize_training_faults(clean, seed=101)
        synth_b = _synthesize_training_faults(clean, seed=202)
        train_df = pd.concat(
            [clean.assign(is_anomaly=0, true_root_cause=RootCause.NORMAL.value), synth_a, synth_b],
            ignore_index=True,
        )

        lstm_train_recon = self.lstm_ae.score(train_df)
        x_train = extract_features(
            train_df,
            self.bounds,
            self.config,
            lstm_recon=lstm_train_recon,
            spatial_offsets=self._spatial_baseline_offset,
        )
        y_bin = train_df["is_anomaly"].astype(int).to_numpy()
        y_cause = train_df["true_root_cause"].astype(str).to_numpy()

        self.fault_clf.fit(x_train, y_bin)
        self.fault_gbdt.set_params(early_stopping=len(x_train) >= 120)
        self.fault_gbdt.fit(x_train, y_bin)
        self.cause_clf.fit(x_train, y_cause)
        self.explainer = SkyGuardExplainer(self.fault_clf, FEATURE_COLUMNS, cause_model=self.cause_clf)

        # 4. Fit dew-point-coupled residual imputers + temporal fallbacks
        self._fit_imputers(clean, clean_base_feats)

        # 5. Inductive Conformal Prediction calibration (Shinkle & Mahapatra, IEEE PESGM 2025)
        clean_x = x_train.iloc[:n_clean].reset_index(drop=True)
        p_rf_c = self.fault_clf.predict_proba(clean_x)[:, 1]
        p_gbdt_c = self.fault_gbdt.predict_proba(clean_x)[:, 1]
        p_ml_c = 0.58 * p_rf_c + 0.42 * p_gbdt_c
        p_iso_c = self._iso_anomaly_prob(clean_x)
        p_lstm_c = lstm_train_recon.anomaly_prob[:n_clean]
        cal_raw = 0.56 * p_ml_c + 0.22 * p_iso_c + 0.22 * p_lstm_c
        self._cal_scores = np.sort(np.asarray(cal_raw, dtype=float))

        imputed_c = self._predict_imputation_block(clean, clean_x)
        self._cal_impute_q95 = {}
        min_ci = {"temp": 0.75, "pres": 0.35, "rhum": 4.5}
        for col in CORE_PARAMETERS:
            valid_m = clean[col].notna().to_numpy()
            if valid_m.any():
                abs_err = np.abs(clean.loc[valid_m, col].to_numpy(dtype=float) - imputed_c[col][valid_m])
                q95 = float(np.quantile(abs_err, 0.95))
                self._cal_impute_q95[col] = round(max(min_ci[col], q95 * 1.15), 2)
            else:
                self._cal_impute_q95[col] = min_ci[col] * 2.0

        self.is_fitted = True
        return self

    @staticmethod
    def _build_spatial_imputer_matrix(df: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """Construct shared spatial peer + thermodynamic features for imputer fit/predict."""
        base_time_cols = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
        nbr_cols = [f"nbr_{c}_median" for c in CORE_PARAMETERS]
        nbr_df = df[nbr_cols].apply(pd.to_numeric, errors="coerce").ffill().bfill()
        x_sp = pd.concat([feats[base_time_cols].reset_index(drop=True), nbr_df.reset_index(drop=True)], axis=1)
        for c in CORE_PARAMETERS:
            x_sp[f"nbr_{c}_roc_1h"] = nbr_df[f"nbr_{c}_median"].diff(1).fillna(0.0).to_numpy(dtype=float)
        nbr_t = nbr_df["nbr_temp_median"].clip(lower=-60.0, upper=65.0)
        nbr_r = nbr_df["nbr_rhum_median"].clip(lower=1.0, upper=100.0)
        x_sp["nbr_dew_point_c"] = compute_dew_point_c(nbr_t, nbr_r).to_numpy(dtype=float)
        return x_sp

    def _fit_imputers(self, clean_df: pd.DataFrame, clean_feats: pd.DataFrame) -> None:
        base_time_cols = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
        has_neighbors = all(f"nbr_{c}_median" in clean_df.columns for c in CORE_PARAMETERS)
        use_es = len(clean_df) >= 120
        sp_all = self._build_spatial_imputer_matrix(clean_df, clean_feats) if has_neighbors else None

        for col in CORE_PARAMETERS:
            valid = clean_df[col].notna().to_numpy()
            if has_neighbors and sp_all is not None:
                reg_sp = HistGradientBoostingRegressor(
                    max_iter=160,
                    max_depth=7,
                    l2_regularization=1.0,
                    early_stopping=use_es,
                    validation_fraction=0.15,
                    random_state=self.config.random_state,
                )
                # Predict microclimate residual over neighbor consensus (Karniadakis 2021 multi-fidelity)
                y_target = clean_df.loc[valid, col].astype(float).to_numpy()
                nbr_ref = sp_all.loc[valid, f"nbr_{col}_median"].to_numpy(dtype=float)
                reg_sp.fit(sp_all.loc[valid], y_target - nbr_ref)
                self._spatial_imputers[col] = reg_sp

            # Single-station fallback imputer using cyclic time + 24h smoothed context
            temp_x = clean_feats.loc[valid, [*base_time_cols]].copy()
            temp_x["roll_mean_24h"] = clean_df[col].astype(float).rolling(24, min_periods=1).mean().loc[valid]
            reg_tm = HistGradientBoostingRegressor(
                max_iter=100,
                max_depth=5,
                l2_regularization=0.5,
                early_stopping=use_es,
                validation_fraction=0.15,
                random_state=self.config.random_state,
            )
            reg_tm.fit(temp_x, clean_df.loc[valid, col].astype(float))
            self._temporal_imputers[col] = reg_tm

        # Fit auxiliary conservative Dew-Point residual imputer for coupled RH reconstruction (Dabrowski 2022)
        if has_neighbors and sp_all is not None:
            valid_td = (clean_df["temp"].notna() & clean_df["rhum"].notna()).to_numpy()
            td_target = compute_dew_point_c(
                clean_df.loc[valid_td, "temp"].astype(float).clip(lower=-60.0, upper=65.0),
                clean_df.loc[valid_td, "rhum"].astype(float).clip(lower=1.0, upper=100.0),
            ).to_numpy(dtype=float)
            nbr_td = sp_all.loc[valid_td, "nbr_dew_point_c"].to_numpy(dtype=float)
            td_reg = HistGradientBoostingRegressor(
                max_iter=160,
                max_depth=7,
                l2_regularization=1.0,
                early_stopping=use_es,
                validation_fraction=0.15,
                random_state=self.config.random_state,
            )
            td_reg.fit(sp_all.loc[valid_td], td_target - nbr_td)
            self._td_spatial_imputer = td_reg

    def _iso_anomaly_prob(self, feats: pd.DataFrame) -> np.ndarray:
        x_scaled = self.preprocessor.transform_scaler(feats[list(BASE_FEATURE_COLUMNS)])
        raw = self.iso_forest.decision_function(x_scaled)
        denom = max(1e-6, self._iso_high - self._iso_low)
        full_norm = np.clip((self._iso_high - raw) / denom, 0.0, 1.0)

        x_sub = self.subspace_scaler.transform(feats[list(SUBSPACE_ISO_COLUMNS)])
        sub_raw = self.iso_subspace.decision_function(x_sub)
        sub_denom = max(1e-6, self._sub_iso_high - self._sub_iso_low)
        sub_norm = np.clip((self._sub_iso_high - sub_raw) / sub_denom, 0.0, 1.0)

        return np.asarray(0.45 * full_norm + 0.55 * sub_norm, dtype=float)

    def _predict_imputation_block(self, df: pd.DataFrame, feats: pd.DataFrame) -> dict[str, np.ndarray]:
        """Shared spatial residual + Magnus dew-point + temporal fallback imputer."""
        base_time_cols = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
        has_neighbors = (
            all(f"nbr_{c}_median" in df.columns for c in CORE_PARAMETERS)
            and len(self._spatial_imputers) == len(CORE_PARAMETERS)
        )
        can_spatial = has_neighbors and not df[[f"nbr_{c}_median" for c in CORE_PARAMETERS]].isna().any().any()

        out: dict[str, np.ndarray] = {}
        if can_spatial:
            x_sp = self._build_spatial_imputer_matrix(df, feats)
            for col in CORE_PARAMETERS:
                nbr_ref = x_sp[f"nbr_{col}_median"].to_numpy(dtype=float)
                resid = self._spatial_imputers[col].predict(x_sp)
                out[col] = nbr_ref + resid

            if self._td_spatial_imputer is not None:
                pred_td = x_sp["nbr_dew_point_c"].to_numpy(dtype=float) + self._td_spatial_imputer.predict(x_sp)
                pred_t = out["temp"]
                rh_from_td = 100.0 * np.exp((17.625 * pred_td) / (243.04 + pred_td)) / np.exp(
                    (17.625 * pred_t) / (243.04 + pred_t)
                )
                rh_from_td = np.clip(rh_from_td, 1.0, 100.0)
                out["rhum"] = np.clip(0.50 * out["rhum"] + 0.50 * rh_from_td, 1.0, 100.0)
        else:
            x_tm_base = feats[base_time_cols].reset_index(drop=True)
            for col in CORE_PARAMETERS:
                fallback = 15.0 if col == "temp" else 1013.0 if col == "pres" else 70.0
                safe_s = pd.to_numeric(df[col], errors="coerce").ffill().bfill().fillna(fallback)
                x_tm = x_tm_base.copy()
                x_tm["roll_mean_24h"] = safe_s.rolling(24, min_periods=1).mean().to_numpy(dtype=float)
                out[col] = self._temporal_imputers[col].predict(x_tm)

        out["rhum"] = np.clip(out["rhum"], 1.0, 100.0)
        return {col: np.round(vals, 2) for col, vals in out.items()}

    def _impute_values(self, df: pd.DataFrame, feats: pd.DataFrame) -> dict[str, np.ndarray]:
        return self._predict_imputation_block(df, feats)

    def _conformal_p_values(self, scores: np.ndarray) -> np.ndarray:
        """Compute finite-sample conformal p-values against clean calibration nonconformity scores."""
        cal = getattr(self, "_cal_scores", None)
        if cal is None or len(cal) == 0:
            return np.clip(1.0 - scores, 0.001, 1.0)
        idx = np.searchsorted(cal, scores, side="left")
        ge_count = len(cal) - idx
        return np.asarray((1.0 + ge_count) / (len(cal) + 1.0), dtype=float)

    @staticmethod
    def _dempster_shafer_belief(
        ml_prob: float,
        temporal_prob: float,
        spatial_sig: float | None,
    ) -> float:
        """Fuse independent ML, temporal KF/LSTM, and spatial graph masses (Le et al., IEEE JSEN 2025)."""
        sources = [float(np.clip(ml_prob, 0.05, 0.95)), float(np.clip(temporal_prob, 0.05, 0.95))]
        if spatial_sig is not None:
            sources.append(float(np.clip(spatial_sig, 0.05, 0.95)))
        b_anom = 0.0
        b_norm = 0.0
        b_unc = 1.0
        for s in sources:
            m_a = 0.85 * s
            m_n = 0.85 * (1.0 - s)
            m_u = 0.15
            conflict = b_anom * m_n + b_norm * m_a
            denom = max(1e-6, 1.0 - conflict)
            new_a = (b_anom * m_a + b_anom * m_u + b_unc * m_a) / denom
            new_n = (b_norm * m_n + b_norm * m_u + b_unc * m_n) / denom
            new_u = (b_unc * m_u) / denom
            b_anom, b_norm, b_unc = new_a, new_n, new_u
        return float(np.clip(b_anom + 0.5 * b_unc, 0.0, 1.0))

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        compute_shap: bool = True,
    ) -> pd.DataFrame:
        """Run full hybrid detection, root-cause classification, XAI, ICP uncertainty, and imputation."""
        if not self.is_fitted:
            raise RuntimeError("SkyGuardDetector must be fitted before calling predict_dataframe.")

        work = df.copy().reset_index(drop=True)
        lstm_recon = self.lstm_ae.score(work)
        feats = extract_features(
            work,
            self.bounds,
            self.config,
            lstm_recon=lstm_recon,
            spatial_offsets=self._spatial_baseline_offset,
        )

        p_rf = self.fault_clf.predict_proba(feats)[:, 1]
        p_gbdt = self.fault_gbdt.predict_proba(feats)[:, 1]
        p_ml = 0.58 * p_rf + 0.42 * p_gbdt
        p_iso = self._iso_anomaly_prob(feats)
        p_lstm = lstm_recon.anomaly_prob
        cause_probs = self.cause_clf.predict_proba(feats)
        cause_classes = self.cause_clf.classes_
        imputed = self._impute_values(work, feats)

        has_neighbors = all(f"nbr_{c}_median" in work.columns for c in CORE_PARAMETERS)

        is_anomalies: list[bool] = []
        scores: list[float] = []
        confidences: list[float] = []
        severities: list[str] = []
        root_causes: list[str] = []
        probable_categories: list[str] = []
        affected_params_list: list[list[str]] = []
        reasons: list[str] = []
        shap_texts: list[str] = []

        # Precompute batch SHAP only for rows that exceed a candidate threshold if compute_shap=True
        shap_matrix: np.ndarray | None = None
        if compute_shap and self.explainer is not None:
            candidate_mask = (
                (p_ml >= 0.25)
                | (feats["missing_flag"] > 0)
                | (feats["sentinel_flag"] > 0)
                | (feats["bounds_flag"] > 0)
                | (feats["dew_point_flag"] > 0)
            )
            if candidate_mask.any():
                shap_matrix = np.zeros((len(work), len(FEATURE_COLUMNS)), dtype=float)
                cand_idx = np.where(candidate_mask)[0]
                shap_matrix[cand_idx] = self.explainer.explain_batch(feats.iloc[cand_idx])

        glr_max_arr = np.maximum.reduce(
            [
                feats["temp_glr_stat"].to_numpy(dtype=float),
                feats["pres_glr_stat"].to_numpy(dtype=float),
                feats["rhum_glr_stat"].to_numpy(dtype=float),
            ]
        )

        for i in range(len(work)):
            row_f = feats.iloc[i]
            raw_row = work.iloc[i]
            is_anom, hybrid_score, conf, sev, cause, reason = self._decide_row(
                row_f=row_f,
                ml_prob=float(p_ml[i]),
                iso_prob=float(p_iso[i]),
                lstm_prob=float(p_lstm[i]),
                cause_probs=cause_probs[i],
                cause_classes=cause_classes,
                has_neighbors=has_neighbors,
            )
            affected = (
                self._infer_affected_parameters(raw_row, row_f, cause)
                if is_anom
                else []
            )
            prob_cat = to_canonical_category(cause, bounds_violated=bool(row_f["bounds_flag"] > 0.5))

            if is_anom and shap_matrix is not None:
                row_shap = shap_matrix[i]
                top_idx = np.argsort(np.abs(row_shap))[::-1][:3]
                shap_str = "; ".join(
                    f"{FEATURE_COLUMNS[int(j)]}={float(row_f.iloc[int(j)]):.2f} (SHAP {row_shap[int(j)]:+.3f})"
                    for j in top_idx
                )
            else:
                shap_str = ""

            is_anomalies.append(is_anom)
            scores.append(round(float(np.clip(hybrid_score, 0.0, 1.0)), 4))
            confidences.append(round(float(np.clip(conf, 0.0, 1.0)), 4))
            severities.append(sev.value)
            root_causes.append(cause.value)
            probable_categories.append(prob_cat.value)
            affected_params_list.append(affected)
            reasons.append(reason)
            shap_texts.append(shap_str)

        score_arr = np.asarray(scores, dtype=float)
        p_vals = self._conformal_p_values(score_arr)
        q95 = getattr(self, "_cal_impute_q95", {"temp": 1.8, "pres": 0.8, "rhum": 9.0})

        out = work.copy()
        out["is_anomaly_pred"] = is_anomalies
        out["anomaly_score"] = scores
        out["conformal_p_value"] = np.round(p_vals, 4)
        out["kf_glr_score"] = np.round(glr_max_arr, 3)
        out["adaptive_sampling_mode"] = [
            "SENTINEL_BURST" if (a or g >= 4.5) else "SPARSE_NORMAL"
            for a, g in zip(is_anomalies, glr_max_arr, strict=False)
        ]
        out["iso_score"] = np.round(p_iso, 4)
        out["lstm_score"] = np.round(p_lstm, 4)
        out["lstm_recon_mse"] = np.round(lstm_recon.recon_mse, 4)
        out["lstm_mahalanobis"] = np.round(
            lstm_recon.mahalanobis_score
            if lstm_recon.mahalanobis_score is not None
            else lstm_recon.recon_mse,
            4,
        )
        out["confidence"] = confidences
        out["severity"] = severities
        out["root_cause_pred"] = root_causes
        out["probable_category"] = probable_categories
        out["affected_parameters"] = affected_params_list
        out["model_version"] = MODEL_VERSION
        out["reason"] = reasons
        out["shap_explanation"] = shap_texts
        out["imputed_temp"] = imputed["temp"]
        out["imputed_pres"] = imputed["pres"]
        out["imputed_rhum"] = imputed["rhum"]
        out["imputed_temp_ci95"] = round(float(q95.get("temp", 1.8)), 2)
        out["imputed_pres_ci95"] = round(float(q95.get("pres", 0.8)), 2)
        out["imputed_rhum_ci95"] = round(float(q95.get("rhum", 9.0)), 2)
        out["sentinel_flag"] = feats["sentinel_flag"].to_numpy()
        out["bounds_flag"] = feats["bounds_flag"].to_numpy()
        return out

    def predict_multi_station(
        self,
        station_frames: dict[str, pd.DataFrame],
        compute_shap: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Run per-station inference while preserving station grouping (F-17 / T-17)."""
        return {
            sid: self.predict_dataframe(frame, compute_shap=compute_shap)
            for sid, frame in station_frames.items()
        }

    def _impute_last_row(self, work: pd.DataFrame, tail_feats: pd.DataFrame) -> dict[str, float]:
        """Impute only the final observation row using real rolling tail context."""
        tail_n = min(len(work), len(tail_feats), 24)
        tail_work = work.tail(tail_n).reset_index(drop=True)
        feats_slice = tail_feats.tail(tail_n).reset_index(drop=True)
        block = self._predict_imputation_block(tail_work, feats_slice)
        return {col: float(block[col][-1]) for col in CORE_PARAMETERS}

    def predict_last_row(
        self,
        window_df: pd.DataFrame,
        compute_shap_on_alert: bool = True,
    ) -> DetectionResult:
        """Fast single-observation inference on the latest row of a sliding window."""
        if not self.is_fitted:
            raise RuntimeError("SkyGuardDetector must be fitted before calling predict_last_row.")

        work = window_df.reset_index(drop=True)
        lstm_recon = self.lstm_ae.score_last(work)
        feats = extract_features(
            work,
            self.bounds,
            self.config,
            lstm_recon=None,
            spatial_offsets=self._spatial_baseline_offset,
        )
        tail_n = min(len(work), 24)
        tail_feats = feats.tail(tail_n).copy().reset_index(drop=True)
        last_pos = len(tail_feats) - 1
        tail_feats.loc[last_pos, "lstm_recon_mse"] = float(lstm_recon.recon_mse[0])
        tail_feats.loc[last_pos, "lstm_temp_err"] = float(lstm_recon.temp_err[0])
        tail_feats.loc[last_pos, "lstm_pres_err"] = float(lstm_recon.pres_err[0])
        tail_feats.loc[last_pos, "lstm_rhum_err"] = float(lstm_recon.rhum_err[0])
        tail_feats.loc[last_pos, "lstm_mahalanobis"] = float(
            lstm_recon.mahalanobis_score[0]
            if lstm_recon.mahalanobis_score is not None
            else lstm_recon.recon_mse[0]
        )
        last_feats = tail_feats.iloc[[-1]].copy()
        row_f = last_feats.iloc[0]

        rf_prob = float(self.fault_clf.predict_proba(last_feats)[0, 1])
        gbdt_prob = float(self.fault_gbdt.predict_proba(last_feats)[0, 1])
        ml_prob = 0.58 * rf_prob + 0.42 * gbdt_prob
        iso_prob = float(self._iso_anomaly_prob(last_feats)[0])
        lstm_prob = float(lstm_recon.anomaly_prob[0])
        cause_probs = self.cause_clf.predict_proba(last_feats)[0]
        has_neighbors = all(f"nbr_{c}_median" in work.columns for c in CORE_PARAMETERS)

        is_anom, hybrid_score, conf, sev, cause, reason = self._decide_row(
            row_f=row_f,
            ml_prob=ml_prob,
            iso_prob=iso_prob,
            lstm_prob=lstm_prob,
            cause_probs=cause_probs,
            cause_classes=self.cause_clf.classes_,
            has_neighbors=has_neighbors,
        )

        imputed = self._impute_last_row(work, tail_feats)
        clipped_score = round(float(np.clip(hybrid_score, 0.0, 1.0)), 4)
        conf_p = round(float(self._conformal_p_values(np.array([clipped_score]))[0]), 4)
        q95 = getattr(self, "_cal_impute_q95", {"temp": 1.8, "pres": 0.8, "rhum": 9.0})
        glr_max = round(
            float(max(row_f["temp_glr_stat"], row_f["pres_glr_stat"], row_f["rhum_glr_stat"])),
            3,
        )
        sampling_mode = "SENTINEL_BURST" if (is_anom or glr_max >= 4.5) else "SPARSE_NORMAL"

        top_contribs: list[FeatureContribution] = []
        shap_str = ""
        if is_anom and compute_shap_on_alert and self.explainer is not None:
            top_contribs = self.explainer.explain_row(last_feats, top_k=5)
            shap_str = self.explainer.format_explanation(top_contribs)

        last_raw = work.iloc[-1]
        affected = self._infer_affected_parameters(last_raw, row_f, cause) if is_anom else []
        prob_cat = to_canonical_category(cause, bounds_violated=bool(row_f["bounds_flag"] > 0.5))
        return DetectionResult(
            timestamp=str(last_raw["time"]),
            station=str(last_raw.get("station", "10637")),
            temp=None if pd.isna(last_raw["temp"]) else float(last_raw["temp"]),
            pres=None if pd.isna(last_raw["pres"]) else float(last_raw["pres"]),
            rhum=None if pd.isna(last_raw["rhum"]) else float(last_raw["rhum"]),
            is_anomaly=is_anom,
            anomaly_score=clipped_score,
            confidence=round(float(np.clip(conf, 0.0, 1.0)), 4),
            severity=sev,
            root_cause=cause,
            reason=reason,
            shap_explanation=shap_str,
            top_features=tuple(top_contribs),
            imputed_temp=imputed["temp"],
            imputed_pres=imputed["pres"],
            imputed_rhum=imputed["rhum"],
            probable_category=prob_cat,
            affected_parameters=tuple(affected),
            model_version=MODEL_VERSION,
            pres_roc_3h=round(float(row_f["pres_roc_3h"]), 2),
            temp_roc_1h=round(float(row_f["temp_roc_1h"]), 2),
            conformal_p_value=conf_p,
            imputed_temp_ci95=round(float(q95.get("temp", 1.8)), 2),
            imputed_pres_ci95=round(float(q95.get("pres", 0.8)), 2),
            imputed_rhum_ci95=round(float(q95.get("rhum", 9.0)), 2),
            kf_glr_score=glr_max,
            adaptive_sampling_mode=sampling_mode,
        )

    def _infer_affected_parameters(
        self,
        raw_row: pd.Series,
        row_f: pd.Series,
        cause: RootCause,
    ) -> list[str]:
        """Identify which meteorological parameter(s) drove an alert."""
        affected: list[str] = []
        for col in CORE_PARAMETERS:
            canon = CANONICAL_PARAMETER_NAMES[col]
            val = raw_row.get(col)
            if pd.isna(val) or float(val) in self.config.sentinel_values:
                affected.append(canon)
                continue
            fval = float(val)
            out_bound = (
                (col == "temp" and (fval < self.bounds.temp_min_c or fval > self.bounds.temp_max_c))
                or (col == "pres" and (fval < self.bounds.pres_min_hpa or fval > self.bounds.pres_max_hpa))
                or (col == "rhum" and (fval < self.bounds.rhum_min_pct or fval > self.bounds.rhum_max_pct))
            )
            roc_high = (
                (col == "temp" and abs(float(row_f["temp_roc_1h"])) > self.bounds.max_temp_roc_c_per_hr * 0.7)
                or (col == "pres" and abs(float(row_f["pres_roc_1h"])) > self.bounds.max_pres_roc_hpa_per_hr * 0.7)
                or (col == "rhum" and abs(float(row_f["rhum_roc_1h"])) > self.bounds.max_rhum_roc_pct_per_hr * 0.7)
            )
            frozen_col = (
                cause == RootCause.FROZEN_SENSOR
                and float(row_f[f"{col}_frozen_streak"]) >= self.config.frozen_min_streak + 1
            )
            spatial_high = (
                (col == "temp" and abs(float(row_f["temp_spatial_diff"])) >= 4.0)
                or (col == "pres" and abs(float(row_f["pres_spatial_diff"])) >= 3.5)
                or (col == "rhum" and abs(float(row_f["rhum_spatial_diff"])) >= 15.0)
            )
            lstm_col = float(row_f.get(f"lstm_{col}_err", 0.0)) > 0.35
            if out_bound or roc_high or frozen_col or spatial_high or lstm_col:
                affected.append(canon)

        if not affected:
            if cause == RootCause.MULTIVARIATE_FAULT:
                return [CANONICAL_PARAMETER_NAMES["temp"], CANONICAL_PARAMETER_NAMES["rhum"]]
            # Pick parameter with largest 24h z-score
            best_col = max(CORE_PARAMETERS, key=lambda c: abs(float(row_f[f"{c}_z_24h"])))
            affected.append(CANONICAL_PARAMETER_NAMES[best_col])
        return affected

    def _decide_row(
        self,
        row_f: pd.Series,
        ml_prob: float,
        iso_prob: float,
        lstm_prob: float,
        cause_probs: np.ndarray,
        cause_classes: np.ndarray,
        has_neighbors: bool,
    ) -> tuple[bool, float, float, Severity, RootCause, str]:
        """Shared per-row physical, spatial, and ML fusion decision engine."""
        missing = row_f["missing_flag"] > 0.5
        sentinel = row_f["sentinel_flag"] > 0.5
        bounds_bad = row_f["bounds_flag"] > 0.5
        roc_bad = row_f["roc_flag"] > 0.5
        dew_bad = row_f["dew_point_flag"] > 0.5

        t_cur = float(row_f["temp_spatial_diff"] - self._spatial_baseline_offset["temp"])
        p_cur = float(row_f["pres_spatial_diff"] - self._spatial_baseline_offset["pres"])
        r_cur = float(row_f["rhum_spatial_diff"] - self._spatial_baseline_offset["rhum"])

        t_frozen = (
            row_f["temp_frozen_streak"] >= self.config.frozen_min_streak + 1
            and (
                row_f["nbr_temp_std_6h"] > 0.35
                or abs(t_cur) >= 0.7
                or (row_f["temp_frozen_streak"] >= 11 and row_f["temp_var_ratio_6h"] < 0.25)
            )
        )
        p_frozen = (
            row_f["pres_frozen_streak"] >= self.config.frozen_min_streak + 1
            and (
                row_f["nbr_pres_std_6h"] > 0.32
                or abs(p_cur) >= 0.6
                or (row_f["pres_frozen_streak"] >= 10 and row_f["pres_var_ratio_6h"] < 0.25)
            )
        )
        r_saturated_night = row_f["rhum"] >= 94.0 and abs(r_cur) < 6.0 and row_f["nbr_rhum_std_6h"] < 2.2
        r_frozen = (
            not r_saturated_night
            and row_f["rhum_frozen_streak"] >= self.config.frozen_min_streak + 1
            and (
                row_f["nbr_rhum_std_6h"] > 2.2
                or abs(r_cur) >= 4.0
                or (row_f["rhum_frozen_streak"] >= 12 and row_f["rhum_var_ratio_6h"] < 0.25)
            )
        )
        all_frozen = (
            row_f["temp_frozen_streak"] >= 5
            and row_f["pres_frozen_streak"] >= 5
            and row_f["rhum_frozen_streak"] >= 5
            and (abs(t_cur) >= 0.5 or abs(p_cur) >= 0.4 or row_f["nbr_temp_std_6h"] > 0.25)
        )
        frozen_detected = bool(t_frozen or p_frozen or r_frozen or all_frozen)

        t_drift = float(row_f["temp_drift_24h"] - self._spatial_baseline_offset["temp"])
        p_drift = float(row_f["pres_drift_24h"] - self._spatial_baseline_offset["pres"])
        r_drift = float(row_f["rhum_drift_24h"] - self._spatial_baseline_offset["rhum"])

        t_drift_48 = float(row_f["temp_drift_48h"] - self._spatial_baseline_offset["temp"])
        p_drift_48 = float(row_f["pres_drift_48h"] - self._spatial_baseline_offset["pres"])
        r_drift_48 = float(row_f["rhum_drift_48h"] - self._spatial_baseline_offset["rhum"])

        t_ewma = float(row_f["temp_ewma_diff"])
        p_ewma = float(row_f["pres_ewma_diff"])
        r_ewma = float(row_f["rhum_ewma_diff"])

        drift_temp_active = (
            abs(t_ewma) >= self.config.drift_temp_bias_c * 0.84
            and (
                abs(t_drift) >= self.config.drift_temp_bias_c * 0.80
                or abs(t_drift_48) >= self.config.drift_temp_bias_c * 0.86
            )
            and abs(t_cur) >= self.config.drift_temp_bias_c * 0.84
            and (t_cur * t_ewma > 0)
            and (t_cur * t_drift > 0 or t_cur * t_drift_48 > 0)
        )
        drift_pres_active = (
            abs(p_ewma) >= self.config.drift_pres_bias_hpa * 0.80
            and (
                abs(p_drift) >= self.config.drift_pres_bias_hpa * 0.78
                or abs(p_drift_48) >= self.config.drift_pres_bias_hpa * 0.84
            )
            and abs(p_cur) >= self.config.drift_pres_bias_hpa * 0.80
            and (p_cur * p_ewma > 0)
            and (p_cur * p_drift > 0 or p_cur * p_drift_48 > 0)
        )
        drift_rhum_active = (
            abs(r_ewma) >= self.config.drift_rhum_bias_pct * 0.94
            and (
                abs(r_drift) >= self.config.drift_rhum_bias_pct * 0.90
                or abs(r_drift_48) >= self.config.drift_rhum_bias_pct * 0.95
            )
            and abs(r_cur) >= self.config.drift_rhum_bias_pct * 0.94
            and (r_cur * r_ewma > 0)
            and (r_cur * r_drift > 0 or r_cur * r_drift_48 > 0)
        )
        drift_detected = bool(drift_temp_active or drift_pres_active or drift_rhum_active)

        spatial_div = bool(
            has_neighbors
            and (
                abs(t_cur) >= self.config.spatial_temp_diff_c
                or abs(p_cur) >= self.config.spatial_pres_diff_hpa
                or abs(r_cur) >= self.config.spatial_rhum_diff_pct
            )
        )
        # Mild local convective shower offset (<3.5 C, <2 hPa) allows up to 29% peer RH diff safely
        rhum_tol = 29.0 if (abs(t_cur) < 3.5 and abs(p_cur) < 2.0) else 22.0
        spatial_consistent = bool(
            has_neighbors
            and abs(t_cur) < 4.5
            and abs(p_cur) < 3.8
            and abs(r_cur) < rhum_tol
            and not drift_detected
        )

        temporal_excursion = bool(
            abs(row_f["temp_z_24h"]) >= 2.5
            or abs(row_f["pres_z_24h"]) >= 2.5
            or abs(row_f["temp_roc_1h"]) >= 4.0
            or abs(row_f["pres_roc_1h"]) >= 2.5
        )

        glr_max = float(max(row_f["temp_glr_stat"], row_f["pres_glr_stat"], row_f["rhum_glr_stat"]))
        glr_prob = float(np.clip(glr_max / 14.0, 0.0, 1.0))
        temporal_ev = 0.72 * lstm_prob + 0.28 * glr_prob
        spatial_sig = (
            float(np.clip(max(abs(t_cur) / 6.0, abs(p_cur) / 5.0, abs(r_cur) / 25.0), 0.0, 1.0))
            if has_neighbors
            else None
        )
        ds_belief = self._dempster_shafer_belief(ml_prob, temporal_ev, spatial_sig)
        hybrid_score = 0.50 * ml_prob + 0.20 * iso_prob + 0.18 * lstm_prob + 0.12 * ds_belief

        if missing or sentinel:
            is_anom = True
            cause = RootCause.COMMUNICATION_ERROR
            hybrid_score = max(hybrid_score, 0.99)
            conf = 0.99
            reason = "Missing telemetry (NaN) or datalogger sentinel error code detected."
        elif bounds_bad:
            is_anom = True
            cause = RootCause.SENSOR_SPIKE
            hybrid_score = max(hybrid_score, 0.96)
            conf = 0.97
            reason = (
                f"WMO physical bounds violated (T={row_f['temp']:.1f} C, "
                f"P={row_f['pres']:.1f} hPa, RH={row_f['rhum']:.1f}%)."
            )
        elif dew_bad:
            is_anom = True
            cause = RootCause.MULTIVARIATE_FAULT
            hybrid_score = max(hybrid_score, 0.93)
            conf = 0.95
            reason = (
                f"Thermodynamic inconsistency: Magnus dew point {row_f['dew_point_c']:.1f} C "
                f"exceeds physical envelope for T={row_f['temp']:.1f} C, RH={row_f['rhum']:.1f}%."
            )
        elif frozen_detected:
            is_anom = True
            cause = RootCause.FROZEN_SENSOR
            hybrid_score = max(hybrid_score, 0.88)
            conf = min(
                0.98,
                0.78 + 0.02 * max(row_f["temp_frozen_streak"], row_f["pres_frozen_streak"], row_f["rhum_frozen_streak"]),
            )
            reason = "Constant sensor output sustained while neighboring stations report active atmospheric change."
        elif spatial_consistent and temporal_excursion:
            is_anom = False
            cause = RootCause.GENUINE_WEATHER_EVENT
            hybrid_score = min(hybrid_score, 0.35)
            conf = 0.92
            reason = "Significant weather transition synchronized across neighboring AWS stations; no sensor fault."
        elif drift_detected and not roc_bad:
            is_anom = True
            cause = RootCause.CALIBRATION_DRIFT
            hybrid_score = max(hybrid_score, 0.84)
            conf = min(0.96, 0.74 + 0.04 * max(abs(t_drift), abs(p_drift), abs(r_drift) / 4.0))
            reason = (
                f"Sustained calibration drift bias vs. neighbor consensus "
                f"(dT={t_drift:+.2f} C, dP={p_drift:+.2f} hPa, dRH={r_drift:+.1f}%)."
            )
        elif (not spatial_consistent and ml_prob >= self.config.anomaly_prob_threshold) or (roc_bad and spatial_div):
            is_anom = True
            excluded = {
                RootCause.NORMAL.value,
                RootCause.GENUINE_WEATHER_EVENT.value,
                RootCause.COMMUNICATION_ERROR.value,
                RootCause.FROZEN_SENSOR.value,
            }
            if not drift_detected:
                excluded.add(RootCause.CALIBRATION_DRIFT.value)
            best_cause = RootCause.MULTIVARIATE_FAULT
            best_p = -1.0
            for cname, cp in zip(cause_classes, cause_probs):
                if cname not in excluded and cp > best_p:
                    best_p = float(cp)
                    best_cause = RootCause(cname)
            if roc_bad and not spatial_consistent:
                cause = (
                    RootCause.SENSOR_SPIKE
                    if abs(row_f["temp_roc_1h"]) > 10 or abs(row_f["pres_roc_1h"]) > 9 or abs(row_f["rhum_roc_1h"]) > 40
                    else best_cause
                )
            else:
                cause = best_cause
            conf = min(0.98, max(0.55, 0.55 * ml_prob + 0.45 * max(best_p, iso_prob, lstm_prob)))
            reason = (
                f"Multivariate/spatial anomaly detected ({cause.value}): "
                f"dT_nbr={t_cur:+.1f} C, dP_nbr={p_cur:+.1f} hPa, dRH_nbr={r_cur:+.1f}%."
            )
        else:
            is_anom = False
            cause = RootCause.GENUINE_WEATHER_EVENT if temporal_excursion and spatial_consistent else RootCause.NORMAL
            hybrid_score = min(hybrid_score, 0.40) if spatial_consistent else hybrid_score
            conf = float(np.clip(1.0 - hybrid_score, 0.55, 0.99))
            reason = (
                "Synchronized regional weather shift."
                if cause == RootCause.GENUINE_WEATHER_EVENT
                else "Normal atmospheric observation within temporal, physical, and spatial bounds."
            )

        sev = self._score_to_severity(is_anom, hybrid_score, cause)
        return is_anom, hybrid_score, conf, sev, cause, reason

    @staticmethod
    def _score_to_severity(is_anomaly: bool, score: float, cause: RootCause) -> Severity:
        if not is_anomaly:
            return Severity.NONE
        if cause == RootCause.COMMUNICATION_ERROR or score >= 0.90:
            return Severity.CRITICAL
        if score >= 0.75:
            return Severity.HIGH
        if score >= 0.58:
            return Severity.MEDIUM
        return Severity.LOW

    def get_model_diagnostics(self) -> dict[str, float | int | str | bool]:
        """Return Breiman OOB generalization diagnostics and IEEE ensemble metadata."""
        return {
            "rf_fault_oob_score": round(float(getattr(self.fault_clf, "oob_score_", 0.0)), 4),
            "rf_cause_oob_score": round(float(getattr(self.cause_clf, "oob_score_", 0.0)), 4),
            "subspace_iso_enabled": True,
            "gbdt_hybrid_enabled": True,
            "kalman_glr_enabled": True,
            "dempster_shafer_fusion": True,
            "conformal_calibration_n": len(getattr(self, "_cal_scores", [])),
            "imputer_mode": "residual+dew_point_aekr+icp",
        }

    def assess_sensor_health(
        self,
        predictions_df: pd.DataFrame,
        station_id: str = "10637",
        window_hours: int = 168,
    ) -> SensorHealthReport:
        """Compute per-sensor health scores, Kalman-Wiener RUL forecasts, and maintenance advice."""
        recent = predictions_df.tail(window_hours).copy()
        feats = extract_features(
            recent,
            self.bounds,
            self.config,
            spatial_offsets=self._spatial_baseline_offset,
        )

        anom_rate = float(recent["is_anomaly_pred"].mean()) * 100.0 if len(recent) else 0.0

        drift_est = {
            "temp": round(float(max(feats["temp_drift_48h"].abs().max(), feats["temp_ewma_diff"].abs().max())), 2),
            "pres": round(float(max(feats["pres_drift_48h"].abs().max(), feats["pres_ewma_diff"].abs().max())), 2),
            "rhum": round(float(max(feats["rhum_drift_48h"].abs().max(), feats["rhum_ewma_diff"].abs().max())), 2),
        }
        cusum_max = {
            p: round(float(feats[f"{p}_cusum"].max()), 2) for p in CORE_PARAMETERS
        }

        comm_count = int((recent["root_cause_pred"] == RootCause.COMMUNICATION_ERROR.value).sum())
        frozen_max = {
            "temp": int(feats["temp_frozen_streak"].max()),
            "pres": int(feats["pres_frozen_streak"].max()),
            "rhum": int(feats["rhum_frozen_streak"].max()),
        }

        param_scores: dict[str, float] = {}
        param_statuses: dict[str, HealthStatus] = {}
        rul_hours: dict[str, float | None] = {}
        actions: list[str] = []

        thresholds = {"temp": 2.8, "pres": 4.0, "rhum": 12.0}
        units = {"temp": "deg C", "pres": "hPa", "rhum": "%"}

        # Two-stage Kalman/Wiener drift-velocity Remaining Useful Life estimation (Nguyen et al., IEEE Access 2025)
        trend_slice = feats.tail(min(len(feats), 72))
        t_idx = np.arange(len(trend_slice), dtype=float)

        for p in CORE_PARAMETERS:
            drift_ratio = min(1.5, drift_est[p] / thresholds[p])
            cusum_pen = 6.0 if cusum_max[p] >= 5.5 else 0.0
            penalty = (
                35.0 * drift_ratio
                + 2.2 * anom_rate
                + cusum_pen
                + (18.0 if frozen_max[p] >= 6 else 0.0)
                + min(25.0, comm_count * 4.0)
            )
            score = float(np.clip(100.0 - penalty, 5.0, 100.0))
            param_scores[p] = round(score, 1)

            if score >= 85.0:
                status = HealthStatus.HEALTHY
            elif score >= 65.0:
                status = HealthStatus.DEGRADING
            elif score >= 40.0:
                status = HealthStatus.MAINTENANCE_REQUIRED
            else:
                status = HealthStatus.CRITICAL_FAULT
            param_statuses[p] = status

            ewma_abs = trend_slice[f"{p}_ewma_diff"].abs().to_numpy(dtype=float)
            slope_h = 0.0
            if len(t_idx) >= 6 and np.var(t_idx) > 1e-6:
                slope_h = float(np.polyfit(t_idx, ewma_abs, 1)[0])
            cur_abs_bias = float(abs(trend_slice[f"{p}_ewma_diff"].iloc[-1])) if len(trend_slice) else drift_est[p]
            rul_p: float | None = None
            if drift_est[p] >= thresholds[p]:
                rul_p = 0.0
            elif slope_h > 0.002 and cur_abs_bias > thresholds[p] * 0.25:
                rem = max(1.0, (thresholds[p] - cur_abs_bias) / slope_h)
                rul_p = round(float(min(rem, 4380.0)), 1)
            rul_hours[p] = rul_p

            if drift_est[p] >= thresholds[p] * 0.75 or cusum_max[p] >= 5.5:
                actions.append(
                    f"Recalibrate {p} sensor (EWMA/48h spatial bias {drift_est[p]:.2f} {units[p]}, CUSUM={cusum_max[p]:.1f})."
                )
            elif rul_p is not None and rul_p <= 168.0:
                actions.append(
                    f"Predictive RUL warning: {p} drift projected to reach {thresholds[p]:.1f} {units[p]} tolerance in ~{rul_p:.0f}h."
                )
            if frozen_max[p] >= 6:
                actions.append(
                    f"Inspect {p} transducer/ADC bus (stuck constant reading for {frozen_max[p]}h)."
                )

        if comm_count > 0:
            actions.append(
                f"Check datalogger telemetry/power link ({comm_count} communication errors in last {len(recent)}h)."
            )
        if not actions:
            actions.append("All sensors operating within WMO tolerances; continue routine monitoring.")

        overall_score = round(float(np.mean(list(param_scores.values()))), 1)
        if overall_score >= 85.0:
            overall_status = HealthStatus.HEALTHY
        elif overall_score >= 65.0:
            overall_status = HealthStatus.DEGRADING
        elif overall_score >= 40.0:
            overall_status = HealthStatus.MAINTENANCE_REQUIRED
        else:
            overall_status = HealthStatus.CRITICAL_FAULT

        finite_ruls = [v for v in rul_hours.values() if v is not None]
        min_rul = min(finite_ruls) if finite_ruls else None
        sampling_mode = (
            "SENTINEL_BURST"
            if overall_status != HealthStatus.HEALTHY or (min_rul is not None and min_rul <= 72.0)
            else "SPARSE_NORMAL"
        )

        return SensorHealthReport(
            station=station_id,
            overall_status=overall_status,
            overall_score=overall_score,
            parameter_scores=param_scores,
            parameter_statuses=param_statuses,
            drift_estimates=drift_est,
            anomaly_rate_pct=round(anom_rate, 2),
            maintenance_actions=tuple(actions),
            estimated_rul_hours=rul_hours,
            min_rul_hours=min_rul,
            adaptive_sampling_mode=sampling_mode,
        )
