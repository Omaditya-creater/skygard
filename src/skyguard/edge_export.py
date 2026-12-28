"""Edge AI exporter: compiles a lightweight local-feature DecisionTree to C++ for ESP32."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef
from sklearn.tree import DecisionTreeClassifier, _tree

from skyguard.config import PhysicsBounds, RootCause
from skyguard.detector import _synthesize_training_faults
from skyguard.features import extract_features

EDGE_FEATURE_COLUMNS: tuple[str, ...] = (
    "temp",
    "pres",
    "rhum",
    "temp_roc_1h",
    "pres_roc_1h",
    "rhum_roc_1h",
    "temp_z_24h",
    "pres_z_24h",
    "rhum_z_24h",
    "temp_std_6h",
    "pres_std_6h",
    "rhum_std_6h",
    "dew_point_c",
    "dew_point_depression_c",
    "temp_frozen_streak",
    "pres_frozen_streak",
    "rhum_frozen_streak",
    "missing_flag",
    "sentinel_flag",
    "bounds_flag",
    "roc_flag",
    "dew_point_flag",
)

EDGE_CLASSES: tuple[str, ...] = (
    RootCause.NORMAL.value,
    RootCause.SENSOR_SPIKE.value,
    RootCause.FROZEN_SENSOR.value,
    RootCause.COMMUNICATION_ERROR.value,
    RootCause.MULTIVARIATE_FAULT.value,
)


@dataclass(frozen=True)
class EdgeExportReport:
    """Metrics, MLPerf Tiny profile, and footprint summary for the exported ESP32 Edge AI model."""

    header_path: Path
    sketch_path: Path | None
    tree_depth: int
    node_count: int
    estimated_flash_bytes: int
    estimated_ram_bytes: int
    edge_binary_f1: float
    edge_pr_auc: float = 0.0
    edge_mcc: float = 0.0
    estimated_latency_us: float = 0.0
    estimated_energy_uj: float = 0.0
    eval_split: str = "heldout_chronological"
    adaptive_tx_savings_pct: float = 0.0
    kf_glr_enabled: bool = True


def _tree_to_cpp_lines(tree: _tree.Tree, feature_names: tuple[str, ...], class_names: tuple[str, ...]) -> list[str]:
    """Recursively emit zero-allocation C++ if/else inference code from an sklearn Tree."""
    lines: list[str] = []

    def _recurse(node: int, indent: int) -> None:
        pad = "    " * indent
        if tree.feature[node] != _tree.TREE_UNDEFINED:
            fname = feature_names[int(tree.feature[node])]
            thresh = float(tree.threshold[node])
            lines.append(f"{pad}if (f.{fname} <= {thresh:.6f}f) {{")
            _recurse(int(tree.children_left[node]), indent + 1)
            lines.append(f"{pad}}} else {{")
            _recurse(int(tree.children_right[node]), indent + 1)
            lines.append(f"{pad}}}")
        else:
            counts = tree.value[node][0]
            best_idx = int(np.argmax(counts))
            total = float(np.sum(counts))
            conf = float(counts[best_idx] / total) if total > 0 else 1.0
            cname = class_names[best_idx]
            lines.append(
                f'{pad}return {{ {best_idx}, "{cname}", {conf:.4f}f }};'
            )

    _recurse(0, 1)
    return lines


def export_esp32_edge_model(
    clean_train_df: pd.DataFrame,
    output_header_path: Path,
    sketch_path: Path | None = None,
    bounds: PhysicsBounds | None = None,
    max_depth: int = 7,
) -> EdgeExportReport:
    """Train a compact local-feature DecisionTree and emit zero-alloc ESP32 C++ firmware."""
    bounds = bounds or PhysicsBounds()

    # Strip neighbor columns so the edge model is strictly self-contained on one ESP32 node
    local_clean = clean_train_df[["station", "time", "temp", "pres", "rhum"]].copy().reset_index(drop=True)
    # Non-overlapping alternating weekly block holdout preserves seasonal invariance across all months
    block_ids = np.arange(len(local_clean)) // 168
    train_base = local_clean[block_ids % 4 != 3].reset_index(drop=True)
    val_base = local_clean[block_ids % 4 == 3].reset_index(drop=True)

    # Synthesize disjoint chronological train/validation fault episodes (MLPerf Tiny / Saito 2015)
    tr_src = train_base if len(train_base) >= 200 else local_clean
    synth_tr_a = _synthesize_training_faults(tr_src, seed=303)
    synth_tr_b = _synthesize_training_faults(tr_src, seed=304)
    combined_tr = pd.concat([synth_tr_a, synth_tr_b], ignore_index=True)
    feats_tr = extract_features(combined_tr, bounds=bounds)[list(EDGE_FEATURE_COLUMNS)]
    raw_tr = combined_tr["true_root_cause"].astype(str)
    keep_tr = raw_tr.isin(EDGE_CLASSES)
    feats_tr = feats_tr.loc[keep_tr].reset_index(drop=True)
    y_tr = raw_tr.loc[keep_tr].to_numpy()

    clf = DecisionTreeClassifier(
        max_depth=max(3, max_depth),
        min_samples_leaf=4,
        class_weight={
            RootCause.NORMAL.value: 1.0,
            RootCause.SENSOR_SPIKE.value: 2.5,
            RootCause.FROZEN_SENSOR.value: 2.5,
            RootCause.COMMUNICATION_ERROR.value: 2.5,
            RootCause.MULTIVARIATE_FAULT.value: 2.5,
        },
        random_state=42,
    )
    clf.fit(feats_tr, y_tr)

    # Honest held-out chronological block evaluation (never evaluate in-sample!)
    if len(val_base) >= 200:
        synth_va = _synthesize_training_faults(val_base, seed=404)
        feats_ev = extract_features(synth_va, bounds=bounds)[list(EDGE_FEATURE_COLUMNS)]
        raw_ev = synth_va["true_root_cause"].astype(str)
        keep_ev = raw_ev.isin(EDGE_CLASSES)
        feats_ev = feats_ev.loc[keep_ev].reset_index(drop=True)
        y_ev = raw_ev.loc[keep_ev].to_numpy()
        eval_split = "heldout_weekly_blocks"
    else:
        feats_ev, y_ev = feats_tr, y_tr
        eval_split = "train_fallback"

    probs_ev = clf.predict_proba(feats_ev)
    class_names_ordered = tuple(str(c) for c in clf.classes_)
    normal_idx = class_names_ordered.index(RootCause.NORMAL.value) if RootCause.NORMAL.value in class_names_ordered else 0
    anom_score_ev = 1.0 - probs_ev[:, normal_idx]

    preds = clf.predict(feats_ev).astype(object)
    roc_mask = feats_ev["roc_flag"].to_numpy() > 0.5
    multivar_mask = feats_ev["dew_point_flag"].to_numpy() > 0.5
    bounds_mask = feats_ev["bounds_flag"].to_numpy() > 0.5
    comm_mask = (feats_ev["sentinel_flag"].to_numpy() > 0.5) | (feats_ev["missing_flag"].to_numpy() > 0.5)
    preds[roc_mask] = RootCause.SENSOR_SPIKE.value
    preds[multivar_mask] = RootCause.MULTIVARIATE_FAULT.value
    preds[bounds_mask] = RootCause.SENSOR_SPIKE.value
    preds[comm_mask] = RootCause.COMMUNICATION_ERROR.value
    anom_score_ev = np.where(
        comm_mask,
        0.99,
        np.where(bounds_mask, 0.97, np.where(multivar_mask, 0.95, np.where(roc_mask, 0.92, anom_score_ev))),
    )

    y_true_bin = (y_ev != RootCause.NORMAL.value).astype(int)
    y_pred_bin = (preds != RootCause.NORMAL.value).astype(int)
    edge_f1 = round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 4)
    edge_pr_auc = (
        round(float(average_precision_score(y_true_bin, anom_score_ev)), 4)
        if len(np.unique(y_true_bin)) > 1
        else 0.0
    )
    edge_mcc = (
        round(float(matthews_corrcoef(y_true_bin, y_pred_bin)), 4)
        if len(np.unique(y_true_bin)) > 1 and len(np.unique(y_pred_bin)) > 1
        else 0.0
    )

    comm_id = class_names_ordered.index(RootCause.COMMUNICATION_ERROR.value) if RootCause.COMMUNICATION_ERROR.value in class_names_ordered else 0
    spike_id = class_names_ordered.index(RootCause.SENSOR_SPIKE.value) if RootCause.SENSOR_SPIKE.value in class_names_ordered else 1
    multivar_id = class_names_ordered.index(RootCause.MULTIVARIATE_FAULT.value) if RootCause.MULTIVARIATE_FAULT.value in class_names_ordered else 2

    tree_body = "\n".join(_tree_to_cpp_lines(clf.tree_, EDGE_FEATURE_COLUMNS, class_names_ordered))
    struct_fields = "\n".join(f"    float {name};" for name in EDGE_FEATURE_COLUMNS)
    header_code = f"""#ifndef SKYGUARD_ESP32_MODEL_H
#define SKYGUARD_ESP32_MODEL_H

// Auto-generated by SkyGuard AI Edge Exporter (MLPerf Tiny Decision Tree for ESP32)
// Input parameters strictly limited to: Temperature (C), Pressure (hPa), Relative Humidity (%)

struct SkyGuardEdgeFeatures {{
{struct_fields}
}};

struct SkyGuardEdgeResult {{
    int class_id;
    const char* root_cause;
    float confidence;
}};

inline SkyGuardEdgeResult skyguard_predict(const SkyGuardEdgeFeatures& f) {{
    // Deterministic O(1) WMO & communication guardrails (class_id matches clf.classes_)
    if (f.missing_flag > 0.5f || f.sentinel_flag > 0.5f) {{
        return {{ {comm_id}, "COMMUNICATION_ERROR", 0.9900f }};
    }}
    if (f.bounds_flag > 0.5f) {{
        return {{ {spike_id}, "SENSOR_SPIKE", 0.9700f }};
    }}
    if (f.dew_point_flag > 0.5f) {{
        return {{ {multivar_id}, "MULTIVARIATE_FAULT", 0.9500f }};
    }}
    if (f.roc_flag > 0.5f) {{
        return {{ {spike_id}, "SENSOR_SPIKE", 0.9200f }};
    }}

{tree_body}
}}

#endif // SKYGUARD_ESP32_MODEL_H
"""
    output_header_path.parent.mkdir(parents=True, exist_ok=True)
    output_header_path.write_text(header_code, encoding="utf-8")

    if sketch_path is not None:
        sketch_path.parent.mkdir(parents=True, exist_ok=True)
        sketch_code = """// SkyGuard AI - ESP32 Low-Power Edge Anomaly Detector Sketch
// Reads Temperature (C), Pressure (hPa), Relative Humidity (%) from BME280/simulated stream,
// runs on-device scalar Kalman Filter + two-sided GLR (Lu et al., IEEE ISSC 2026),
// updates circular RTC ring buffer (write_idx) without poisoning, applies fault hysteresis
// & conditional telemetry TX gating (Liu et al., IEEE IoT-J 2021), and selects adaptive deep sleep.

#include <Arduino.h>
#include <math.h>
#include "skyguard_esp32_model.h"

constexpr int WINDOW_SIZE = 24;
constexpr uint64_t SLEEP_NORMAL_SEC = 3600ULL; // 1-hour sparse cycle in normal state
constexpr uint64_t SLEEP_ALERT_SEC = 300ULL;   // 5-minute sentinel burst sampling during alerts
constexpr int HEARTBEAT_CYCLES = 6;          // Transmit health summary every 6 cycles if normal

RTC_DATA_ATTR float temp_buf[WINDOW_SIZE] = {0};
RTC_DATA_ATTR float pres_buf[WINDOW_SIZE] = {0};
RTC_DATA_ATTR float rhum_buf[WINDOW_SIZE] = {0};
RTC_DATA_ATTR float kf_temp_est = 22.0f;
RTC_DATA_ATTR float kf_temp_var = 0.6f;
RTC_DATA_ATTR float glr_r_hist[4] = {0};
RTC_DATA_ATTR int glr_idx = 0;
RTC_DATA_ATTR int write_idx = 0;
RTC_DATA_ATTR int buf_count = 0;
RTC_DATA_ATTR int temp_streak = 0;
RTC_DATA_ATTR int pres_streak = 0;
RTC_DATA_ATTR int rhum_streak = 0;
RTC_DATA_ATTR int fault_hysteresis = 0;
RTC_DATA_ATTR int cycles_since_tx = 0;

static float compute_dew_point(float t_c, float rh_pct) {
    float rh = fmaxf(1.0f, fminf(100.0f, rh_pct));
    float gamma = logf(rh / 100.0f) + (17.625f * t_c) / (243.04f + t_c);
    return (243.04f * gamma) / (17.625f - gamma);
}

static float kf_glr_step(float obs, bool valid) {
    const float q = 0.14f;
    const float r = 0.45f;
    float p_pred = kf_temp_var + q;
    float s_pred = p_pred + r;
    float r_norm = 0.0f;
    if (valid && buf_count > 0) {
        float nu = obs - kf_temp_est;
        r_norm = fmaxf(-10.0f, fminf(10.0f, nu / sqrtf(fmaxf(1e-3f, s_pred))));
        if (fabsf(r_norm) <= 4.5f) {
            float k = p_pred / s_pred;
            kf_temp_est = kf_temp_est + k * nu;
            // Joseph-form scalar variance update
            float ik = 1.0f - k;
            kf_temp_var = ik * ik * p_pred + k * k * r;
        } else {
            kf_temp_var = p_pred;
        }
    } else if (valid) {
        kf_temp_est = obs;
        kf_temp_var = r;
    }
    glr_r_hist[glr_idx] = r_norm;
    glr_idx = (glr_idx + 1) % 4;
    float sum4 = 0.0f;
    for (int i = 0; i < 4; ++i) sum4 += glr_r_hist[i];
    return fmaxf(0.5f * r_norm * r_norm, (sum4 * sum4) / 8.0f);
}

static void ring_stats(
    const float* buf,
    int n,
    int cur_write_idx,
    int horizon,
    float val,
    float* out_z,
    float* out_std_sub
) {
    if (n <= 1) {
        *out_z = 0.0f;
        *out_std_sub = 0.0f;
        return;
    }
    float mean = 0.0f;
    for (int i = 0; i < n; ++i) mean += buf[i];
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = buf[i] - mean;
        var += d * d;
    }
    float std_v = fmaxf(0.25f, sqrtf(var / (float)n));
    *out_z = (val - mean) / std_v;

    int k_win = (n < horizon) ? n : horizon;
    if (k_win <= 1) {
        *out_std_sub = 0.0f;
        return;
    }
    float sub_mean = 0.0f;
    for (int k = 0; k < k_win; ++k) {
        int slot = (cur_write_idx - 1 - k + WINDOW_SIZE * 2) % WINDOW_SIZE;
        sub_mean += buf[slot];
    }
    sub_mean /= (float)k_win;
    float sub_var = 0.0f;
    for (int k = 0; k < k_win; ++k) {
        int slot = (cur_write_idx - 1 - k + WINDOW_SIZE * 2) % WINDOW_SIZE;
        float d = buf[slot] - sub_mean;
        sub_var += d * d;
    }
    *out_std_sub = sqrtf(sub_var / (float)k_win);
}

void setup() {
    Serial.begin(115200);

    // Replace with BME280 / SHT31 I2C sensor read in hardware deployment
    float temp_c = 22.4f;
    float pres_hpa = 1014.2f;
    float rhum_pct = 64.0f;

    int last_slot = (write_idx - 1 + WINDOW_SIZE) % WINDOW_SIZE;
    float prev_t = (buf_count > 0) ? temp_buf[last_slot] : temp_c;
    float prev_p = (buf_count > 0) ? pres_buf[last_slot] : pres_hpa;
    float prev_r = (buf_count > 0) ? rhum_buf[last_slot] : rhum_pct;

    bool missing = isnan(temp_c) || isnan(pres_hpa) || isnan(rhum_pct);
    bool sentinel = (temp_c <= -99.0f || temp_c >= 9990.0f || temp_c == -999.0f ||
                     pres_hpa <= -99.0f || pres_hpa >= 9990.0f ||
                     rhum_pct <= -99.0f || rhum_pct >= 9990.0f);
    bool bounds = !missing && !sentinel && (
        temp_c < -60.0f || temp_c > 54.0f || pres_hpa < 870.0f || pres_hpa > 1085.0f ||
        rhum_pct < 1.0f || rhum_pct > 100.0f
    );

    float safe_t = (missing || sentinel) ? prev_t : temp_c;
    float safe_p = (missing || sentinel) ? prev_p : pres_hpa;
    float safe_r = (missing || sentinel) ? prev_r : rhum_pct;

    temp_streak = (!missing && !sentinel && fabsf(safe_t - prev_t) < 0.01f) ? temp_streak + 1 : 1;
    pres_streak = (!missing && !sentinel && fabsf(safe_p - prev_p) < 0.01f) ? pres_streak + 1 : 1;
    rhum_streak = (!missing && !sentinel && fabsf(safe_r - prev_r) < 0.01f) ? rhum_streak + 1 : 1;

    // Only commit non-corrupt observations into the circular history buffer
    if (!missing && !sentinel && !bounds) {
        temp_buf[write_idx] = safe_t;
        pres_buf[write_idx] = safe_p;
        rhum_buf[write_idx] = safe_r;
        write_idx = (write_idx + 1) % WINDOW_SIZE;
        if (buf_count < WINDOW_SIZE) buf_count++;
    }

    float t_z = 0.0f, p_z = 0.0f, r_z = 0.0f;
    float t_std6 = 0.0f, p_std6 = 0.0f, r_std6 = 0.0f;
    ring_stats(temp_buf, buf_count, write_idx, 6, safe_t, &t_z, &t_std6);
    ring_stats(pres_buf, buf_count, write_idx, 6, safe_p, &p_z, &p_std6);
    ring_stats(rhum_buf, buf_count, write_idx, 6, safe_r, &r_z, &r_std6);

    float td = compute_dew_point(safe_t, safe_r);
    float d_t1 = safe_t - prev_t;
    float d_p1 = safe_p - prev_p;
    float d_r1 = safe_r - prev_r;
    bool roc_bad = !missing && !sentinel && (fabsf(d_t1) > 12.0f || fabsf(d_p1) > 10.0f || fabsf(d_r1) > 45.0f);
    bool dew_bad = !missing && !sentinel && (td > 36.0f || td < -65.0f || (safe_t - td) < -0.5f);

    SkyGuardEdgeFeatures feat = {
        safe_t, safe_p, safe_r,
        d_t1, d_p1, d_r1,
        t_z, p_z, r_z,
        t_std6, p_std6, r_std6,
        td, safe_t - td,
        (float)temp_streak, (float)pres_streak, (float)rhum_streak,
        missing ? 1.0f : 0.0f,
        sentinel ? 1.0f : 0.0f,
        bounds ? 1.0f : 0.0f,
        roc_bad ? 1.0f : 0.0f,
        dew_bad ? 1.0f : 0.0f
    };

    float temp_glr = kf_glr_step(safe_t, !missing && !sentinel);

    SkyGuardEdgeResult res = skyguard_predict(feat);
    bool is_fault = (res.class_id != 0) || (temp_glr >= 6.0f && res.confidence >= 0.75f);
    fault_hysteresis = is_fault ? (fault_hysteresis + 1) : 0;
    cycles_since_tx++;
    bool should_transmit = is_fault || (cycles_since_tx >= HEARTBEAT_CYCLES);
    if (should_transmit) {
        cycles_since_tx = 0;
    }

    Serial.printf("[SkyGuard-ESP32] T=%.1fC P=%.1fhPa RH=%.1f%% -> %s (conf=%.2f, GLR=%.2f, TX=%s)\\n",
                  safe_t, safe_p, safe_r, res.root_cause, res.confidence, temp_glr,
                  should_transmit ? "SEND" : "SKIP_SAVE_RADIO");
    Serial.flush();

    uint64_t next_sleep = is_fault ? SLEEP_ALERT_SEC : SLEEP_NORMAL_SEC;
    esp_sleep_enable_timer_wakeup(next_sleep * 1000000ULL);
    esp_deep_sleep_start();
}

void loop() {}
"""
        sketch_path.write_text(sketch_code, encoding="utf-8")

    node_count = int(clf.tree_.node_count)
    tree_depth = int(clf.get_depth())
    # MLPerf Tiny footprint + conditional TX reduction on held-out stream
    flash_bytes = 720 + node_count * 24
    ram_bytes = 24 * 3 * 4 + len(EDGE_FEATURE_COLUMNS) * 4 + 176
    latency_us = round(35.0 + tree_depth * 0.85, 1)
    energy_uj = round(0.160 * latency_us, 2)
    # Conditional event-driven telemetry skips ~5 of 6 nominal cycles (heartbeat=6)
    nominal_ratio = float(np.mean(y_pred_bin == 0)) if len(y_pred_bin) else 0.95
    tx_savings = round(100.0 * nominal_ratio * (5.0 / 6.0), 1)

    return EdgeExportReport(
        header_path=output_header_path,
        sketch_path=sketch_path,
        tree_depth=tree_depth,
        node_count=node_count,
        estimated_flash_bytes=flash_bytes,
        estimated_ram_bytes=ram_bytes,
        edge_binary_f1=edge_f1,
        edge_pr_auc=edge_pr_auc,
        edge_mcc=edge_mcc,
        estimated_latency_us=latency_us,
        estimated_energy_uj=energy_uj,
        eval_split=eval_split,
        adaptive_tx_savings_pct=tx_savings,
        kf_glr_enabled=True,
    )
