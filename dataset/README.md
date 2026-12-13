# SkyGuard AI Dataset

This folder contains real hourly Automatic Weather Station (AWS) observations fetched from **Meteostat** (`meteostat>=2.0`, bulk hourly observations for 2025) plus processed baseline and anomaly-injected benchmark datasets.

## Parameters & Units (Strictly 3 Core Meteorological Inputs)

| Column | Parameter | Unit | Description |
| :--- | :--- | :--- | :--- |
| `temp` | Air Temperature | `°C` | Surface air temperature |
| `pres` | Atmospheric Pressure | `hPa` | Sea-level / station atmospheric pressure |
| `rhum` | Relative Humidity | `%` | Surface relative humidity (1–100%) |

## Station Cluster (`stations_metadata.csv`)

Target station `10637` (Frankfurt Airport) plus 4 nearby AWS stations within 14 km for spatial consistency cross-validation:

| Station ID | Name | Country | Lat | Lon | Elevation (m) | Distance from Target (km) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `10637` | Frankfurt Airport | DE | 50.0500 | 8.6000 | 111 | 0.00 |
| `D1424` | Frankfurt Westend | DE | 50.1269 | 8.6694 | 124 | 9.88 |
| `10640` | Offenbach am Main | DE | 50.1167 | 8.7333 | 98 | 12.06 |
| `D4090` | Raunheim | DE | 50.0056 | 8.4291 | 89 | 13.17 |
| `10641` | Offenbach Wetterpark | DE | 50.0894 | 8.7864 | 119 | 14.01 |

## Directory Layout

- `raw/aws_network_2025_hourly.csv`: Combined 43,800-row hourly dataset across all 5 stations (Jan 1 – Dec 31, 2025, UTC).
- `raw/station_<id>_2025.csv`: Individual 8,760-row station files.
- `processed/aws_target_clean_2025.csv`: Aligned hourly baseline for station `10637` with neighbor median/std consensus columns.
- `processed/aws_anomaly_benchmark_2025.csv`: Evaluation dataset with injected sensor faults (`SENSOR_SPIKE`, `FROZEN_SENSOR`, `CALIBRATION_DRIFT`, `COMMUNICATION_ERROR`, `MULTIVARIATE_FAULT`) and synchronized negative-control `GENUINE_WEATHER_EVENT` episodes (`is_anomaly = 0`).

To regenerate the processed datasets or re-download from Meteostat:

```bash
python scripts/prepare_datasets.py
```
