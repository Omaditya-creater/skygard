# SkyGuard AI (`skyguard-hybrid-3.0.0`)

**Intelligent Real-Time Anomaly Detection, Self-Healing Imputation & Disaster Assimilation Guard for Automatic Weather Stations (AWS)**

SkyGuard AI continuously monitors Automatic Weather Stations using **strictly the three core meteorological parameters** and separates **real severe weather emergencies** (cyclones, heatwaves, frontal shifts) from **sensor and telemetry faults** (datalogger blackouts, electrical spikes, frozen transducers, calibration drift, and thermodynamic inconsistency):

| Parameter | Symbol | Unit | Valid WMO Physical Bounds |
| :--- | :--- | :--- | :--- |
| Air Temperature | `temp` | `°C` | `-60.0` to `+54.0 °C` |
| Atmospheric Pressure | `pres` | `hPa` | `870.0` to `1085.0 hPa` |
| Relative Humidity | `rhum` | `%` | `1.0` to `100.0 %` |

> **Full Engineering & Research Report:** [docs/SkyGuard_AI_Improvements_and_New_Features_Report.pdf](docs/SkyGuard_AI_Improvements_and_New_Features_Report.pdf) · **Research Archive (45 Papers incl. 8 IEEE PDFs):** [docs/SkyGuard_AI_Research_Papers/00_INDEX.md](docs/SkyGuard_AI_Research_Papers/00_INDEX.md)

---

## How SkyGuard AI Works (Visual Diagrams)

### 1. End-to-End 6-Stage AI & Physics Pipeline

Every incoming reading flows through causal clean buffering, physics & Kalman-GLR feature extraction, multi-model scoring, statistical calibration, explainable reasoning, and self-healing estimation:

```mermaid
flowchart LR
    A["AWS Inputs
Temp (°C), Pres (hPa), RH (%)
+ Regional Neighbor AWS"] --> B["Preprocessing & Clean Buffer
ADTCD Sentinel/Spike Filter
70 Physics, Spatial & KF-GLR Features"]

    subgraph C["Parallel Anomaly & Evidence Engines"]
      direction TB
      C1["Full & Subspace
Isolation Forest"]
      C2["Reverse-Target Attention
LSTM Autoencoder + seq2GMM"]
      C3["2D Joseph Kalman Filter
+ Multi-Window GLR"]
      C4["RF + GBDT Ensemble
+ Dempster-Shafer Fusion"]
    end

    B --> C
    C --> D["Inductive Conformal Calibration
p-value & Symmetric ±95% CI"]
    D --> E{"Genuine Weather Event
vs. Sensor Fault?"}
    E -->|"Neighbors Agree"| F["TRUST_EMERGENCY
IMD / NWP Safe Assimilation
(0 Storm False Alarms)"]
    E -->|"Fault Detected"| G["QUARANTINE & SELF-HEAL
Microclimate + Dew-Point AEKR Imputer
TreeSHAP Reasoning + Kalman-Wiener RUL"]
    B --> H["ESP32 TinyML Export
C++ Tree + KF-GLR + TX Gate
(1,560 B Flash, 78.8% TX Saved)"]
```

### 2. Weather Emergency vs. Sensor Fault Decision Logic

A simple threshold alert cannot tell whether `44.5 °C` or `989.5 hPa` is a sensor breakdown or a dangerous heatwave/cyclone. SkyGuard combines physical laws, thermodynamics, time-series streaks, and regional station agreement:

```mermaid
flowchart TD
    S["New Observation: T, P, RH"] --> Q1{"NaN or -999.9 / 9999
Datalogger Sentinel?"}
    Q1 -->|Yes| F1["COMMUNICATION_ERROR
Quarantine & Replace with Self-Healed CI95"]
    Q1 -->|No| Q2{"Violates WMO Physics Bounds
or Violent 1h Step Jump?"}
    Q2 -->|Yes| F2["SENSOR_SPIKE
Quarantine & Impute"]
    Q2 -->|No| Q3{"Dew-Point / Vapor Pressure
Thermodynamically Impossible?"}
    Q3 -->|Yes| F3["MULTIVARIATE_FAULT
Cross-Sensor Mismatch"]
    Q3 -->|No| Q4{"Flat Output ≥ 5h While
Neighbor AWS Stations Vary?"}
    Q4 -->|Yes| F4["FROZEN_SENSOR
Calm-Night Plateau Disambiguated"]
    Q4 -->|No| Q5{"Nearby AWS Stations Move
in Synchronized Consensus?"}
    Q5 -->|"Yes (Weather Shift)"| W["GENUINE_WEATHER_EVENT or NORMAL
Allow Raw Data into Disaster Early Warning"]
    Q5 -->|"No (Single Station Diverges)"| Q6{"Sustained 24h-48h Bias
or High Ensemble Score?"}
    Q6 -->|"Drift Slope"| F5["CALIBRATION_DRIFT
Predict RUL & Schedule Maintenance"]
    Q6 -->|"Normal"| N["NORMAL Verified Telemetry"]
```

### 3. Real-Time Anti-Self-Poisoning Stream Flow (`ADTCD`)

If a sensor sends `-999.9` or `+55 °C` once, naive sliding-window systems push that corrupt number into their rolling average—corrupting every subsequent prediction. SkyGuard prevents this with **ADTCD clean buffering**:

```mermaid
sequenceDiagram
    participant Sensor as AWS / Open-Meteo / CSV Stream
    participant Buffer as RealTimeStreamEngine Buffer (72h)
    participant AI as SkyGuardDetector (v3.0.0)
    participant DB as SQLite + Dashboard UI

    Sensor->>Buffer: Raw reading (e.g. T = -999.9 °C fault)
    Buffer->>AI: Append temporarily to evaluate current step
    AI-->>AI: Detect COMMUNICATION_ERROR + compute self-healed T_hat & ±CI95
    AI->>Buffer: Replace -999.9 in sliding memory with clean T_hat (never raw -999.9!)
    AI->>DB: Save immutable raw reading separately + raise prioritized alert
    Sensor->>Buffer: Next hour normal reading (T = 21.4 °C)
    Buffer->>AI: Clean unpoisoned rolling baseline -> accurately verified NORMAL
```

---

## Plain-English Guide to Dashboard Outputs

When you analyze a reading, stream live weather data, or inspect a station in the browser UI, here is what each output tells you:

| Output Field | Plain-English Meaning |
| :--- | :--- |
| **Root Cause & Severity** | Diagnoses *why* the reading failed (`COMMUNICATION_ERROR`, `SENSOR_SPIKE`, `FROZEN_SENSOR`, `CALIBRATION_DRIFT`, `MULTIVARIATE_FAULT`) or confirms `GENUINE_WEATHER_EVENT` / `NORMAL`. |
| **Conformal `p`-value** | Statistically calibrated anomaly test (`0.0` to `1.0`). Smaller values (e.g., `p < 0.05`) mean the observation is genuinely rare compared to clean calibration telemetry. |
| **Self-Healed Estimate & `±95% CI`** | Estimated true temperature, pressure, and humidity reconstructed from neighboring stations + physical relationships, plus a distribution-free 95% confidence range. |
| **`KF-GLR` Score & Sampling Mode** | Kalman-Filter Generalized Likelihood Ratio change-point score. Switches sensor sampling guidance between `SPARSE_NORMAL` (save power) and `SENTINEL_BURST` (high-rate monitoring). |
| **Kalman-Wiener Est. `RUL`** | Estimated **Remaining Useful Life** (hours remaining until gradual sensor calibration drift exceeds WMO tolerances) for proactive field maintenance. |
| **SHAP / Physics Explanation** | Human-readable top drivers from `TreeSHAP` (for example: high `temp_spatial_z`, abnormal `temp_glr_stat`, or high `lstm_mahalanobis`). |
| **Assimilation Gate (`TRUST_EMERGENCY` vs. `QUARANTINE`)** | Tells NWP models and disaster desks whether a reading is safe for cyclone/heatwave alerts or must be substituted with the imputed estimate. |

---

## Architecture Modules (`src/skyguard/`)

1. **Historical AWS + Live Ingestion** ([data_loader.py](src/skyguard/data_loader.py), [ingestion.py](src/skyguard/ingestion.py), [public_weather.py](src/skyguard/public_weather.py)): Loads 2025 Meteostat multi-station hourly CSVs (`43,800` rows across 5 German AWS stations within 14 km), validates schemas, detects duplicates/gaps, and polls Open-Meteo / MET Norway with an automatic offline synoptic fallback.
2. **Preprocessing** ([preprocessing.py](src/skyguard/preprocessing.py)): Flags sentinel datalogger codes, builds cyclic diurnal/seasonal encodings, and normalizes clean sequences.
3. **70-Feature Physics, Spatial & Kalman Bank** ([features.py](src/skyguard/features.py)): Distance-weighted peer medians, Alduchov-Eskridge-Magnus vapor pressure & dew point residuals, causal EWMA & forgetting two-sided CUSUM drift stats, 6h local/peer variance ratios, 1D high-pass conv residuals, spatial Graph Laplacian smoothness (`graph_laplacian_temp_z`), and Joseph-form 2D Kalman Filter + multi-window GLR (`*_glr_stat`).
4. **Deep + Tree + Evidence Fusion Detector** ([lstm_autoencoder.py](src/skyguard/lstm_autoencoder.py), [detector.py](src/skyguard/detector.py)): Reverse-target Luong-attention `LSTMAutoencoder` (`seq_len=24`) with Mahalanobis covariance + `K=4` diagonal bottleneck GMM (`seq2GMM`), Full & Subspace `IsolationForest`, `RandomForest` + `HistGradientBoostingClassifier`, Dempster-Shafer fusion, Inductive Conformal `p`-values/CI95, and coupled residual + AEKR dew-point self-healing imputation.
5. **Explainability, Streaming, Storage & Disaster Gate** ([explainer.py](src/skyguard/explainer.py), [streaming.py](src/skyguard/streaming.py), [storage.py](src/skyguard/storage.py), [disaster.py](src/skyguard/disaster.py), [api.py](src/skyguard/api.py), [web_ui.py](src/skyguard/web_ui.py)): Local-accuracy verified `TreeSHAP`, `RLock`-synchronized `RealTimeStreamEngine` with ADTCD clean buffering, immutable SQLite raw history + alert lifecycle/export, IMD heat/cyclone hazard ranking, and Three.js 3D + Plotly UI.
6. **ESP32 Edge AI Firmware** ([edge_export.py](src/skyguard/edge_export.py), [esp32_skyguard.ino](firmware/esp32_skyguard/esp32_skyguard.ino)): Exports a zero-allocation C++ Decision Tree (`skyguard_esp32_model.h`) paired with on-device scalar `kf_glr_step()`, `O(1)` RTC circular buffering, fault hysteresis, conditional 6-cycle radio TX gating, and adaptive `300s / 3600s` deep sleep.

---

## Verified H2 2025 Benchmark Performance (`skyguard-hybrid-3.0.0`)

Evaluated on **4,380 unseen H2 2025 hourly rows** at target AWS `10637` (`133` injected multi-type fault hours + `24` genuine severe weather event hours, sourced from [outputs/evaluation_report.json](outputs/evaluation_report.json)):

| Metric | Baseline / 1-Line | SkyGuard `v1.1.0` | SkyGuard `v2.0.0` | SkyGuard `v3.0.0` |
| :--- | :---: | :---: | :---: | :---: |
| **Precision / Recall** | 0.3200 / 0.1805 | 0.8908 / 0.7970 | 0.9504 / 0.8647 | **0.9504 / 0.8647** |
| **Point F1 / MCC** | 0.2308 / — | 0.8413 / — | 0.9055 / 0.9038 | **0.9055 / 0.9038** |
| **Wu & Keogh Event F1 / Recall** | 1-Line F1: `0.2086` | — | — | **0.9388 / 1.0000** |
| **PR-AUC (Imbalanced)** | 0.2059 | 0.7972 | 0.9124 | **0.9152 (30.14× lift)** |
| **ROC-AUC / Mean Delay** | — / — | 0.9744 / 1.23 h | 0.9925 / 0.77 h | **0.9921 / 0.77 h** |
| **Weather Storm False Alarms** | 4 / 24 h | **0 / 24 h** | **0 / 24 h** | **0 / 24 h** |
| **Imputation RMSE (T / P / RH)** | — | 1.371 °C / 0.403 / 6.266% | 0.996 °C / 0.380 / 5.730% | **0.996 °C / 0.380 hPa / 5.730%** |
| **ESP32 Edge (Flash / RAM / F1 / TX Saved)** | — | No held-out / TX gate | 1,416 B / 520 B / 0.8182 / — | **1,560 B / 552 B / 0.8182 / 78.8%** |

---

## Project Structure

```text
SkyGuard Ai/
├── dataset/
│   ├── raw/                              # Real 2025 Meteostat hourly CSVs (5 stations, 43,800 rows)
│   ├── processed/                        # Clean baseline + anomaly-injected benchmark CSVs
│   ├── stations_metadata.csv             # Station coordinates & distances from target (10637)
│   └── README.md
├── docs/
│   ├── SkyGuard_AI_Improvements_and_New_Features_Report.pdf  # 4-page technical & benchmark report
│   ├── SkyGuard_AI_Research_Papers/      # Curated research index (45 PDFs + 8 IEEE papers in 08_/)
│   ├── FTL_STATUS.md                     # Feature Traceability List (F-01..F-18) status matrix
│   └── USE_CASES.md                      # Meteorological, operational & hardware use cases
├── firmware/
│   └── esp32_skyguard/
│       └── esp32_skyguard.ino            # ESP32 deep-sleep Edge AI + KF-GLR + TX-gated sketch
├── outputs/                              # Evaluation JSON/CSV, HTML dashboard, ESP32 header (.h)
├── scripts/
│   └── prepare_datasets.py               # Dataset download & benchmark generator
├── src/skyguard/                         # Core library, REST API, 3D Web UI, ML & Edge exporter
├── tests/                                # 22 automated unit & FTL/API compliance tests
└── .env.example                          # Configurable runtime environment variables
```

---

## Quickstart (Run in Browser)

Run one command (or double-click `start_skyguard.bat` on Windows) to initialize telemetry, start the local web server, and open the 3D UI in your browser:

```bash
python app.py
```

Then open `http://127.0.0.1:8000/` and explore the 4 tabs:
1. **Disaster Command & 3D Network**: Trigger simulated storms vs. spikes, stream Open-Meteo / MET Norway telemetry live, inspect Conformal `p`-value + `±95% CI` + `KF-GLR`, and manage prioritized anomaly alerts.
2. **3D Phase Space & Sensor Health**: Rotate `(Temp × Pressure × Humidity)` trajectories, compare observed vs. self-healed series, and check per-sensor **Kalman-Wiener Est. RUL** & maintenance guidance.
3. **Upload CSV & Evaluation**: Upload your own weather CSV (`temp, pres, rhum`), explore flagged series/root causes interactively, and verify benchmark Event-F1 metrics.
4. **ESP32 Edge AI**: Inspect Flash/RAM footprint + radio **TX savings (`78.8%`)** and download `skyguard_esp32_model.h` + `esp32_skyguard.ino`.

---

## CLI, Offline Install & Verification Commands

### 1. Retrain Full Pipeline & Regenerate Artifacts

```powershell
$env:PYTHONPATH = "src"
python -m skyguard.cli run
```

### 2. Offline / Proxy-Blocked Installation & CI

```powershell
.\scripts\install_offline.ps1
# or directly:
python -m pip install --no-index --find-links=wheels -r requirements.lock
```

Automated CI runs via `.github/workflows/ci.yml` (`ruff`, `mypy`, `pytest`, and quickstart smoke check).

### 3. Run Linter, Type Checker, and Test Suite

```bash
python -m ruff check src tests app.py scripts
python -m mypy src app.py scripts
python -m pytest -v --tb=short
```
