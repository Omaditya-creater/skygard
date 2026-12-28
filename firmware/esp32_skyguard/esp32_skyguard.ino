// SkyGuard AI - ESP32 Low-Power Edge Anomaly Detector Sketch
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

    Serial.printf("[SkyGuard-ESP32] T=%.1fC P=%.1fhPa RH=%.1f%% -> %s (conf=%.2f, GLR=%.2f, TX=%s)\n",
                  safe_t, safe_p, safe_r, res.root_cause, res.confidence, temp_glr,
                  should_transmit ? "SEND" : "SKIP_SAVE_RADIO");
    Serial.flush();

    uint64_t next_sleep = is_fault ? SLEEP_ALERT_SEC : SLEEP_NORMAL_SEC;
    esp_sleep_enable_timer_wakeup(next_sleep * 1000000ULL);
    esp_deep_sleep_start();
}

void loop() {}
