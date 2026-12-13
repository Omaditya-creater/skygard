"""Edge AI exporter: compiles a lightweight local-feature DecisionTree to C++ for ESP32."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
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
    "dew_point_c",
    "dew_point_depression_c",
    "temp_frozen_streak",
    "pres_frozen_streak",
    "rhum_frozen_streak",
    "missing_flag",
    "sentinel_flag",
    "bounds_flag",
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
    """Metrics and footprint summary for the exported ESP32 C++ Edge AI model."""

    header_path: Path
    sketch_path: Path | None
    tree_depth: int
    node_count: int
    estimated_flash_bytes: int
    estimated_ram_bytes: int
    edge_binary_f1: float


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
    max_depth: int = 6,
) -> EdgeExportReport:
    """Train a compact edge DecisionTree on local-only features and emit ESP32 C++ code."""
    bounds = bounds or PhysicsBounds()

    # Strip neighbor columns so the edge model is strictly self-contained on one ESP32 node
    local_clean = clean_train_df[["station", "time", "temp", "pres", "rhum"]].copy()
    synth = _synthesize_training_faults(local_clean, seed=303)
    combined = pd.concat(
        [local_clean.assign(is_anomaly=0, true_root_cause=RootCause.NORMAL.value), synth],
        ignore_index=True,
    )

    feats = extract_features(combined, bounds=bounds)[list(EDGE_FEATURE_COLUMNS)]
    raw_causes = combined["true_root_cause"].astype(str)
    keep_mask = raw_causes.isin(EDGE_CLASSES)
    feats = feats.loc[keep_mask].reset_index(drop=True)
    mapped_causes = raw_causes.loc[keep_mask].to_numpy()

    clf = DecisionTreeClassifier(
        max_depth=max(max_depth, 7),
        min_samples_leaf=4,
        class_weight={
            RootCause.NORMAL.value: 1.0,
            RootCause.SENSOR_SPIKE.value: 2.0,
            RootCause.FROZEN_SENSOR.value: 2.0,
            RootCause.COMMUNICATION_ERROR.value: 2.0,
            RootCause.MULTIVARIATE_FAULT.value: 2.0,
        },
        random_state=42,
    )
    clf.fit(feats, mapped_causes)

    # Evaluate using the exact same O(1) guardrails + DecisionTree emitted to C++
    preds = clf.predict(feats).astype(object)
    preds[feats["dew_point_flag"].to_numpy() > 0.5] = RootCause.MULTIVARIATE_FAULT.value
    preds[feats["bounds_flag"].to_numpy() > 0.5] = RootCause.SENSOR_SPIKE.value
    preds[(feats["sentinel_flag"].to_numpy() > 0.5) | (feats["missing_flag"].to_numpy() > 0.5)] = RootCause.COMMUNICATION_ERROR.value

    y_true_bin = (mapped_causes != RootCause.NORMAL.value).astype(int)
    y_pred_bin = (preds != RootCause.NORMAL.value).astype(int)
    edge_f1 = round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 4)

    class_names_ordered = tuple(str(c) for c in clf.classes_)
    tree_body = "\n".join(_tree_to_cpp_lines(clf.tree_, EDGE_FEATURE_COLUMNS, class_names_ordered))

    struct_fields = "\n".join(f"    float {name};" for name in EDGE_FEATURE_COLUMNS)
    header_code = f"""#ifndef SKYGUARD_ESP32_MODEL_H
#define SKYGUARD_ESP32_MODEL_H

// Auto-generated by SkyGuard AI Edge Exporter (TinyML Decision Tree for ESP32)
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
    // Deterministic O(1) WMO & communication guardrails
    if (f.missing_flag > 0.5f || f.sentinel_flag > 0.5f) {{
        return {{ 3, "COMMUNICATION_ERROR", 0.9900f }};
    }}
    if (f.bounds_flag > 0.5f) {{
        return {{ 1, "SENSOR_SPIKE", 0.9700f }};
    }}
    if (f.dew_point_flag > 0.5f) {{
        return {{ 4, "MULTIVARIATE_FAULT", 0.9500f }};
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
// computes local rolling + Magnus dew-point features, runs skyguard_predict(), and enters deep sleep.

#include <Arduino.h>
#include <math.h>
#include "skyguard_esp32_model.h"

constexpr int WINDOW_SIZE = 24;
constexpr uint64_t SLEEP_SECONDS = 3600ULL; // 1-hour synoptic cycle (adjust for real-time sub-minute polling)

RTC_DATA_ATTR float temp_buf[WINDOW_SIZE] = {0};
RTC_DATA_ATTR float pres_buf[WINDOW_SIZE] = {0};
RTC_DATA_ATTR float rhum_buf[WINDOW_SIZE] = {0};
RTC_DATA_ATTR int buf_count = 0;
RTC_DATA_ATTR int temp_streak = 0;
RTC_DATA_ATTR int pres_streak = 0;
RTC_DATA_ATTR int rhum_streak = 0;

static float compute_dew_point(float t_c, float rh_pct) {
    float rh = fmaxf(1.0f, fminf(100.0f, rh_pct));
    float gamma = logf(rh / 100.0f) + (17.625f * t_c) / (243.04f + t_c);
    return (243.04f * gamma) / (17.625f - gamma);
}

static void ring_stats(const float* buf, int n, float val, float* out_z) {
    if (n <= 1) { *out_z = 0.0f; return; }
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
}

void setup() {
    Serial.begin(115200);

    // Replace with BME280 / SHT31 I2C sensor read in hardware deployment
    float temp_c = 22.4f;
    float pres_hpa = 1014.2f;
    float rhum_pct = 64.0f;

    float prev_t = (buf_count > 0) ? temp_buf[(buf_count - 1) % WINDOW_SIZE] : temp_c;
    float prev_p = (buf_count > 0) ? pres_buf[(buf_count - 1) % WINDOW_SIZE] : pres_hpa;
    float prev_r = (buf_count > 0) ? rhum_buf[(buf_count - 1) % WINDOW_SIZE] : rhum_pct;

    temp_streak = (fabsf(temp_c - prev_t) < 0.01f) ? temp_streak + 1 : 1;
    pres_streak = (fabsf(pres_hpa - prev_p) < 0.01f) ? pres_streak + 1 : 1;
    rhum_streak = (fabsf(rhum_pct - prev_r) < 0.01f) ? rhum_streak + 1 : 1;

    int idx = buf_count % WINDOW_SIZE;
    temp_buf[idx] = temp_c;
    pres_buf[idx] = pres_hpa;
    rhum_buf[idx] = rhum_pct;
    if (buf_count < WINDOW_SIZE) buf_count++;

    float t_z = 0.0f, p_z = 0.0f, r_z = 0.0f;
    ring_stats(temp_buf, buf_count, temp_c, &t_z);
    ring_stats(pres_buf, buf_count, pres_hpa, &p_z);
    ring_stats(rhum_buf, buf_count, rhum_pct, &r_z);

    float td = compute_dew_point(temp_c, rhum_pct);
    bool missing = isnan(temp_c) || isnan(pres_hpa) || isnan(rhum_pct);
    bool sentinel = (temp_c <= -99.0f || temp_c >= 999.0f || rhum_pct <= -99.0f || rhum_pct >= 999.0f);
    bool bounds = (temp_c < -60.0f || temp_c > 54.0f || pres_hpa < 870.0f || pres_hpa > 1085.0f || rhum_pct < 1.0f || rhum_pct > 100.0f);
    bool dew_bad = (td > 36.0f || td < -65.0f || (temp_c - td) < -0.5f);

    SkyGuardEdgeFeatures feat = {
        temp_c, pres_hpa, rhum_pct,
        temp_c - prev_t, pres_hpa - prev_p, rhum_pct - prev_r,
        t_z, p_z, r_z,
        td, temp_c - td,
        (float)temp_streak, (float)pres_streak, (float)rhum_streak,
        missing ? 1.0f : 0.0f,
        sentinel ? 1.0f : 0.0f,
        bounds ? 1.0f : 0.0f,
        dew_bad ? 1.0f : 0.0f
    };

    SkyGuardEdgeResult res = skyguard_predict(feat);
    Serial.printf("[SkyGuard-ESP32] T=%.1fC P=%.1fhPa RH=%.1f%% -> %s (conf=%.2f)\\n",
                  temp_c, pres_hpa, rhum_pct, res.root_cause, res.confidence);

    // Low-power deep sleep between observations (~10 uA draw on ESP32)
    esp_sleep_enable_timer_wakeup(SLEEP_SECONDS * 1000000ULL);
    esp_deep_sleep_start();
}

void loop() {}
"""
        sketch_path.write_text(sketch_code, encoding="utf-8")

    node_count = int(clf.tree_.node_count)
    # Approximate compiled flash size (~24 bytes per node + 512 bytes guardrail/struct overhead)
    flash_bytes = 512 + node_count * 24
    # RAM: 24-sample x 3 floats ring buffer (288B) + SkyGuardEdgeFeatures struct (68B) + stack
    ram_bytes = 24 * 3 * 4 + len(EDGE_FEATURE_COLUMNS) * 4 + 128

    return EdgeExportReport(
        header_path=output_header_path,
        sketch_path=sketch_path,
        tree_depth=int(clf.get_depth()),
        node_count=node_count,
        estimated_flash_bytes=flash_bytes,
        estimated_ram_bytes=ram_bytes,
        edge_binary_f1=edge_f1,
    )
