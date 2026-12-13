# Feature Traceability List (FTL) — Implementation & Verification Status

Maps every requirement (`F-01` through `F-18`) and test (`T-01` through `T-18`) from the SkyGuard AI FTL/PRD/FSD/SAD/TAD specifications to the implemented modules and automated tests.

| Feature ID | Feature / Requirement | Implemented Component | Verification Test | Status |
| :--- | :--- | :--- | :--- | :--- |
| F-01 | Import historical AWS CSV | `src/skyguard/ingestion.py`, `src/skyguard/data_loader.py` | `T-01` (`test_t01_t02_t03_schema_validation_gaps_and_duplicates`, `test_real_meteostat_dataset_loads`) | Tested |
| F-02 | Validate required fields & types | `src/skyguard/ingestion.py` (`SchemaValidationError`, `validate_observation_payload`) | `T-02` (`test_t01_t02_t03_schema_validation_gaps_and_duplicates`, `test_http_api_upload_observation_422_and_alerts`) | Tested |
| F-03 | Detect missing records & time gaps | `src/skyguard/ingestion.py` (`is_time_gap`, `is_duplicate`), `src/skyguard/preprocessing.py` | `T-03` (`test_t01_t02_t03_schema_validation_gaps_and_duplicates`) | Tested |
| F-04 | Detect invalid-range values | `src/skyguard/config.py` (`PhysicsBounds`), `src/skyguard/features.py` | `T-04` (`test_feature_extraction_physics_and_flags`, `test_detector_end_to_end_cases`) | Tested |
| F-05 | Detect sudden spikes | `src/skyguard/detector.py`, `src/skyguard/features.py` | `T-05` (`test_detector_end_to_end_cases`, `test_t08_evaluation_pr_auc_and_baseline_comparison`) | Tested |
| F-06 | Detect frozen values | `src/skyguard/features.py` (`_consecutive_equal_streak`), `src/skyguard/detector.py` | `T-06` (`test_detector_end_to_end_cases`) | Tested |
| F-07 | Detect gradual drift | `src/skyguard/features.py` (`*_drift_24h`, `*_drift_48h`), `src/skyguard/detector.py` | `T-07` (`test_anomaly_injector_categories` + H2 2025 benchmark) | Tested |
| F-08 | Learn temporal patterns | `src/skyguard/lstm_autoencoder.py` (`LSTMAutoencoder`), `src/skyguard/preprocessing.py` | `T-08` (`test_preprocessor_and_lstm_autoencoder`, `test_t08_evaluation_pr_auc_and_baseline_comparison`) | Tested |
| F-09 | Analyse parameter relationships | `src/skyguard/features.py` (Magnus dew point, vapor pressure, spatial & cross-sensor features) | `T-09` (`test_detector_end_to_end_cases`) | Tested |
| F-10 | Produce anomaly score & PR-AUC | `src/skyguard/detector.py`, `src/skyguard/evaluation.py` | `T-10` (`test_t08_evaluation_pr_auc_and_baseline_comparison`) | Tested |
| F-11 | Assign severity & probable cause | `src/skyguard/config.py` (`CanonicalCategory`, `Severity`), `src/skyguard/detector.py` | `T-11` (`test_detector_end_to_end_cases`, `test_http_api_upload_observation_422_and_alerts`) | Tested |
| F-12 | Explain flagged observations | `src/skyguard/explainer.py` (`SkyGuardExplainer` SHAP) | `T-12` (`test_detector_end_to_end_cases`) | Tested |
| F-13 | Display charts, alerts & operator UI | `src/skyguard/dashboard.py`, `src/skyguard/api.py` (`GET /`, `/alerts`) | `T-13` (`test_detector_end_to_end_cases`, `test_http_api_upload_observation_422_and_alerts`) | Tested |
| F-14 | Show station health | `src/skyguard/detector.py` (`assess_sensor_health`), `src/skyguard/evaluation.py`, `src/skyguard/api.py` | `T-14` (`test_t15_t16_t17_multi_station_immutability_and_alert_lifecycle`, `test_http_api_upload_observation_422_and_alerts`) | Tested |
| F-15 | Export filtered alerts & results | `src/skyguard/storage.py` (`export_alerts_csv`), `src/skyguard/api.py` (`GET /alerts/export`) | `T-15` (`test_t15_t16_t17_multi_station_immutability_and_alert_lifecycle`, `test_http_api_upload_observation_422_and_alerts`) | Tested |
| F-16 | Estimate corrected value separately | `src/skyguard/detector.py` (`imputed_*`), `src/skyguard/storage.py` (raw immutability) | `T-16` (`test_t15_t16_t17_multi_station_immutability_and_alert_lifecycle`) | Tested |
| F-17 | Support multi-station data | `src/skyguard/ingestion.py` (`build_multi_station_frames`), `src/skyguard/detector.py` (`predict_multi_station`) | `T-17` (`test_t15_t16_t17_multi_station_immutability_and_alert_lifecycle`) | Tested |
| F-18 | Edge inference (ESP32 C++ export) | `src/skyguard/edge_export.py` (`export_esp32_edge_model`), `firmware/esp32_skyguard/esp32_skyguard.ino` | `T-18` (`test_streaming_engine_and_esp32_export`, flash/RAM estimates computed) | Implemented (hardware flashing deferred to physical ESP32) |
