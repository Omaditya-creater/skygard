// SkyGuard AI - ESP32 Low-Power Edge Anomaly Detector Sketch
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
    Serial.printf("[SkyGuard-ESP32] T=%.1fC P=%.1fhPa RH=%.1f%% -> %s (conf=%.2f)\n",
                  temp_c, pres_hpa, rhum_pct, res.root_cause, res.confidence);

    // Low-power deep sleep between observations (~10 uA draw on ESP32)
    esp_sleep_enable_timer_wakeup(SLEEP_SECONDS * 1000000ULL);
    esp_deep_sleep_start();
}

void loop() {}
