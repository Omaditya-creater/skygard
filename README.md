# SkyGuard AI

**Intelligent Real-Time Anomaly Detection System for Temperature, Pressure, and Humidity Sensors in Automatic Weather Stations (AWS)**

SkyGuard AI implements a 6-stage ML & physics architecture operating strictly on the three core AWS parameters:

- Temperature (`temp`, `°C`)
- Atmospheric Pressure (`pres`, `hPa`)
- Relative Humidity (`rhum`, `%`)

### 6-Stage ML & IEEE Research Architecture (`skyguard-hybrid-3.0.0`)
1. **Historical AWS Dataset + Live Sensor Data**: Multi-station 2025 Meteostat hourly telemetry + ADTCD anti-self-poisoning real-time streaming buffer (`Temperature`, `Pressure`, `Humidity`).
2. **Data Preprocessing** (`preprocessing.py`): Missing/sentinel telemetry detection, safe short-gap interpolation, cyclic diurnal/seasonal time features, and `StandardScaler`.
3. **Anomaly Detection Models** (`IsolationForest` + `lstm_autoencoder.py`): Parallel full & subspace `IsolationForest`, Reverse-Target Attention `LSTMAutoencoder` with `seq2GMM` latent density scoring (`seq_len=24`), Joseph-form Kalman Filter + multi-window GLR (`_kalman_filter_glr`), and Dempster-Shafer belief fusion.
4. **Multivariate Consistency Analysis** (`features.py`, `detector.py`): 70 temporal, Magnus thermodynamic, high-pass convolutional, EWMA/CUSUM drift, spatial Graph Laplacian, Inductive Conformal `p`-value / 95% CI, and Kalman-Wiener RUL features.
5. **Explainable AI (SHAP)** (`explainer.py`): `shap.TreeExplainer` per-observation feature contributions across physical, spatial, GLR, and LSTM reconstruction error signals.
6. **SkyGuard AI Dashboard & Edge AI** (`dashboard.py`, `web_ui.py`, `edge_export.py`): Interactive 3D station network & telemetry UI plus ESP32 firmware with on-device Kalman-GLR and conditional TX gating.

---

## Project Structure

```text
SkyGuard Ai/
├── dataset/
│   ├── raw/                          # Real 2025 Meteostat hourly CSVs (5 stations, 43,800 rows)
│   ├── processed/                    # Clean baseline + anomaly-injected benchmark CSVs
│   ├── stations_metadata.csv         # Station coordinates & distances from target (10637)
│   └── README.md
├── docs/
│   ├── FTL_STATUS.md                 # Feature Traceability List (F-01..F-18) status matrix
│   └── USE_CASES.md                  # Detailed meteorological & hardware use cases
├── examples/
│   └── quickstart_demo.py            # Executable end-to-end example
├── firmware/
│   └── esp32_skyguard/
│       └── esp32_skyguard.ino        # Low-power ESP32 deep-sleep Edge AI sketch
├── outputs/                          # Generated dashboard HTML, SQLite DB, ESP32 header, JSON/CSV reports
├── scripts/
│   └── prepare_datasets.py           # Dataset download & benchmark generator
├── src/skyguard/
│   ├── config.py                     # WMO bounds, RuntimeConfig, RootCause/CanonicalCategory/AlertStatus
│   ├── data_loader.py                # Meteostat downloader & spatial neighbor aligner
│   ├── ingestion.py                  # Schema validation, duplicate/gap detection & multi-station frames
│   ├── preprocessing.py              # Missing values, scaling, and cyclic time features
│   ├── lstm_autoencoder.py           # Sequence-to-Sequence LSTM Autoencoder (BPTT + Adam)
│   ├── features.py                   # Temporal, Magnus thermodynamics, spatial, drift & LSTM features
│   ├── anomaly_injector.py           # Labeled fault + genuine severe weather event injector
│   ├── explainer.py                  # SHAP TreeExplainer wrapper & diagnostic formatter
│   ├── detector.py                   # Hybrid IsolationForest + LSTM + RF detector, imputer & health monitor
│   ├── evaluation.py                 # PR-AUC, per-category metrics, delay & threshold-baseline comparison
│   ├── storage.py                    # SQLite repository (raw_observations, alerts lifecycle, model_registry)
│   ├── api.py                        # REST API server & Operator Console (SAD section 8 / TAD section 9)
│   ├── streaming.py                  # Bounded sliding-window real-time streaming engine
│   ├── edge_export.py                # ESP32 C++ TinyML Decision Tree exporter
│   ├── dashboard.py                  # Interactive Plotly HTML dashboard (Alerts, Severity, Confidence, Health)
│   ├── pipeline.py                   # Strict temporal train/test evaluation pipeline
│   └── cli.py                        # CLI entry point (prepare-data, run, stream-demo, serve)
├── tests/
│   ├── test_skyguard.py              # Core pipeline & ML unit tests
│   └── test_ftl_compliance.py        # FTL/PRD/FSD/SAD/TAD compliance tests
└── .env.example                      # Configurable runtime environment variables
```

---

## Quickstart (Easiest Way)

Run one command (or double-click `start_skyguard.bat` on Windows) to prepare data, start the SkyGuard AI web app, and open it in your browser:

```bash
python app.py
```

Then use the 4 clean browser tabs at `http://127.0.0.1:8000/`:
1. **Live Sensor Check & Alerts**: Test readings (or click 1-click presets), see Severity, Confidence, Root Cause, SHAP explanation, Corrected Estimate, and manage/export alerts.
2. **Charts & Sensor Health**: Inspect per-sensor health bars, maintenance advice, and interactive time-series charts.
3. **Upload CSV & Evaluation**: Upload your own CSV and inspect H2 2025 benchmark evaluation metrics.
4. **ESP32 Edge AI**: Inspect footprint and download `skyguard_esp32_model.h` & `esp32_skyguard.ino`.

---

## Advanced / CLI Commands

### 1. Prepare / Inspect Dataset
Raw hourly 2025 Meteostat observations for station `10637` (Frankfurt Airport) and 4 surrounding stations (`10640`, `10641`, `D1424`, `D4090`) are stored in `dataset/raw/`. To regenerate the clean baseline and anomaly-injected benchmark datasets:

```bash
python scripts/prepare_datasets.py
```

### 2. Run the Full Pipeline (Train, Evaluate, Stream, Export ESP32, Build Dashboard)

```powershell
$env:PYTHONPATH = "src"
python -m skyguard.cli run
```

Outputs written to `outputs/`:
- `outputs/skyguard_dashboard.html` — Interactive Plotly dashboard (time series, imputed curves, anomaly root causes, sensor health, SHAP drivers)
- `outputs/evaluation_report.json` — Precision, Recall, F1, ROC-AUC, Imputation RMSE, Streaming Latency, and ESP32 Footprint
- `outputs/esp32/skyguard_esp32_model.h` — Zero-allocation C++ Edge AI header for ESP32
- `firmware/esp32_skyguard/esp32_skyguard.ino` — Complete ESP32 deep-sleep sketch

### 3. Run the Quickstart Example or Live Prompt Use-Case Demo

```bash
python examples/quickstart_demo.py
```

Or via CLI:

```powershell
$env:PYTHONPATH = "src"
python -m skyguard.cli stream-demo
```

### 4. Launch REST API & Operator Console (SAD §8 / TAD §9)

```powershell
$env:PYTHONPATH = "src"
python -m skyguard.cli serve --port 8000
```

### 5. Offline / Proxy-Blocked Installation & CI/CD

If PyPI is blocked by a network proxy, install all locked runtime and test dependencies offline from the local `wheels/` package cache:

```powershell
.\scripts\install_offline.ps1
# or directly:
python -m pip install --no-index --find-links=wheels -r requirements.lock
```

To rebuild `requirements.lock` and `wheels/` from the current environment:

```bash
python scripts/build_wheelhouse.py
```

Automated CI runs via `.github/workflows/ci.yml` (`ruff`, `mypy`, `pytest`, and quickstart smoke test).

### 6. Run Tests, Linter, and Type Checker

```bash
pytest -v
ruff check src tests app.py
mypy src app.py
```
