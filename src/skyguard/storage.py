"""SQLite repository implementing SAD section 7 storage and FSD alert lifecycle."""

from __future__ import annotations

import ast
import csv
import io
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from skyguard.config import VALID_ALERT_TRANSITIONS, AlertStatus
from skyguard.preprocessing import parse_utc_timestamps


def _normalize_string_list(value: Any) -> list[str]:
    """Parse list-like metadata (JSON array, Python repr list, or scalar) safely."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item is not None and str(item).strip()]
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if item is not None and str(item).strip()]
    except json.JSONDecodeError:
        pass
    try:
        literal = ast.literal_eval(text)
        if isinstance(literal, (list, tuple)):
            return [str(item) for item in literal if item is not None and str(item).strip()]
    except (ValueError, SyntaxError):
        pass
    return [part.strip() for part in text.split(",") if part.strip()]


@dataclass(frozen=True)
class AlertRecord:
    """Operator-facing alert record (FSD section 4.5)."""

    alert_id: int
    station_id: str
    timestamp: str
    affected_parameters: list[str]
    observed_values: dict[str, float | None]
    imputed_values: dict[str, float]
    anomaly_score: float
    confidence: float
    severity: str
    probable_category: str
    root_cause: str
    explanation: str
    model_version: str
    status: str
    operator_note: str
    created_at: str
    updated_at: str


class SkyGuardRepository:
    """SQLite persistence layer preserving immutable raw observations and alert workflow state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA temp_store = MEMORY;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS raw_observations (
                    station_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    temperature_c REAL,
                    pressure_hpa REAL,
                    relative_humidity_pct REAL,
                    source_name TEXT NOT NULL,
                    ingested_at TEXT NOT NULL,
                    PRIMARY KEY (station_id, timestamp)
                );

                CREATE TABLE IF NOT EXISTS processed_observations (
                    station_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    is_time_gap INTEGER NOT NULL DEFAULT 0,
                    time_gap_minutes REAL NOT NULL DEFAULT 60.0,
                    missing_flag INTEGER NOT NULL DEFAULT 0,
                    sentinel_flag INTEGER NOT NULL DEFAULT 0,
                    bounds_flag INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (station_id, timestamp)
                );

                CREATE TABLE IF NOT EXISTS anomaly_results (
                    station_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    is_anomaly INTEGER NOT NULL,
                    anomaly_score REAL NOT NULL,
                    confidence REAL NOT NULL,
                    severity TEXT NOT NULL,
                    probable_category TEXT NOT NULL,
                    root_cause TEXT NOT NULL,
                    affected_parameters TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    imputed_temperature_c REAL,
                    imputed_pressure_hpa REAL,
                    imputed_relative_humidity_pct REAL,
                    model_version TEXT NOT NULL,
                    PRIMARY KEY (station_id, timestamp)
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    station_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    affected_parameters TEXT NOT NULL,
                    observed_values TEXT NOT NULL,
                    imputed_values TEXT NOT NULL,
                    anomaly_score REAL NOT NULL,
                    confidence REAL NOT NULL,
                    severity TEXT NOT NULL,
                    probable_category TEXT NOT NULL,
                    root_cause TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'new',
                    operator_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (station_id, timestamp)
                );

                CREATE TABLE IF NOT EXISTS model_registry (
                    model_version TEXT PRIMARY KEY,
                    trained_at TEXT NOT NULL,
                    training_rows INTEGER NOT NULL,
                    feature_schema TEXT NOT NULL,
                    metrics_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_alerts_status_sev_time
                    ON alerts (status, severity, created_at);
                CREATE INDEX IF NOT EXISTS idx_raw_source_time
                    ON raw_observations (source_name, timestamp);
                CREATE INDEX IF NOT EXISTS idx_anom_station_time
                    ON anomaly_results (station_id, is_anomaly, timestamp);
                """
            )

    def save_raw_observations(self, raw_df: pd.DataFrame, source_name: str = "upload.csv") -> int:
        """Persist raw observations immutably (INSERT OR IGNORE never overwrites existing raw rows)."""
        if raw_df.empty:
            return 0
        now_iso = datetime.now(UTC).isoformat()
        time_col = raw_df["time"] if "time" in raw_df.columns else raw_df["timestamp"]
        ts_list = [ts.isoformat() for ts in parse_utc_timestamps(time_col)]
        sid_col = raw_df["station"] if "station" in raw_df.columns else raw_df["station_id"]
        t_col = raw_df["temp"] if "temp" in raw_df.columns else raw_df["temperature_c"]
        p_col = raw_df["pres"] if "pres" in raw_df.columns else raw_df["pressure_hpa"]
        rh_col = raw_df["rhum"] if "rhum" in raw_df.columns else raw_df["relative_humidity_pct"]

        rows: list[tuple[Any, ...]] = [
            (
                str(sid),
                ts,
                None if pd.isna(t) else float(t),
                None if pd.isna(p) else float(p),
                None if pd.isna(rh) else float(rh),
                source_name,
                now_iso,
            )
            for ts, sid, t, p, rh in zip(ts_list, sid_col, t_col, p_col, rh_col, strict=False)
        ]
        with self._connect() as conn:
            cur = conn.executemany(
                """
                INSERT OR IGNORE INTO raw_observations
                (station_id, timestamp, temperature_c, pressure_hpa, relative_humidity_pct, source_name, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            return int(cur.rowcount)

    def save_detection_results(self, pred_df: pd.DataFrame, model_version: str) -> int:
        """Store processed quality flags, anomaly results, and alerts (leaving raw_observations untouched)."""
        if pred_df.empty:
            return 0
        now_iso = datetime.now(UTC).isoformat()
        ts_list = [ts.isoformat() for ts in parse_utc_timestamps(pred_df["time"])]
        proc_rows: list[tuple[Any, ...]] = []
        anom_rows: list[tuple[Any, ...]] = []
        alert_rows: list[tuple[Any, ...]] = []

        for idx, (_, r) in enumerate(pred_df.iterrows()):
            ts = ts_list[idx]
            sid = str(r.get("station", "10637"))
            is_anom = bool(r["is_anomaly_pred"])
            affected_json = json.dumps(_normalize_string_list(r.get("affected_parameters", "[]")))

            proc_rows.append(
                (
                    sid,
                    ts,
                    int(bool(r.get("is_time_gap", False))),
                    float(r.get("time_gap_minutes", 60.0)),
                    int(pd.isna(r.get("temp")) or pd.isna(r.get("pres")) or pd.isna(r.get("rhum"))),
                    int(r.get("sentinel_flag", 0) > 0.5),
                    int(r.get("bounds_flag", 0) > 0.5),
                )
            )

            prob_cat = str(r.get("probable_category", r["root_cause_pred"]))
            expl = str(r["shap_explanation"] or r["reason"])

            anom_rows.append(
                (
                    sid,
                    ts,
                    int(is_anom),
                    float(r["anomaly_score"]),
                    float(r["confidence"]),
                    str(r["severity"]).lower(),
                    prob_cat,
                    str(r["root_cause_pred"]),
                    affected_json,
                    expl,
                    float(r["imputed_temp"]),
                    float(r["imputed_pres"]),
                    float(r["imputed_rhum"]),
                    model_version,
                )
            )

            if is_anom:
                obs_json = json.dumps(
                    {
                        "temperature_c": None if pd.isna(r["temp"]) else float(r["temp"]),
                        "pressure_hpa": None if pd.isna(r["pres"]) else float(r["pres"]),
                        "relative_humidity_pct": None if pd.isna(r["rhum"]) else float(r["rhum"]),
                    }
                )
                imp_json = json.dumps(
                    {
                        "temperature_c": float(r["imputed_temp"]),
                        "pressure_hpa": float(r["imputed_pres"]),
                        "relative_humidity_pct": float(r["imputed_rhum"]),
                    }
                )
                alert_rows.append(
                    (
                        sid,
                        ts,
                        affected_json,
                        obs_json,
                        imp_json,
                        float(r["anomaly_score"]),
                        float(r["confidence"]),
                        str(r["severity"]).lower(),
                        prob_cat,
                        str(r["root_cause_pred"]),
                        expl,
                        model_version,
                        AlertStatus.NEW.value,
                        "",
                        now_iso,
                        now_iso,
                    )
                )

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO processed_observations
                (station_id, timestamp, is_time_gap, time_gap_minutes, missing_flag, sentinel_flag, bounds_flag)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                proc_rows,
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO anomaly_results
                (station_id, timestamp, is_anomaly, anomaly_score, confidence, severity,
                 probable_category, root_cause, affected_parameters, explanation,
                 imputed_temperature_c, imputed_pressure_hpa, imputed_relative_humidity_pct, model_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                anom_rows,
            )
            if alert_rows:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO alerts
                    (station_id, timestamp, affected_parameters, observed_values, imputed_values,
                     anomaly_score, confidence, severity, probable_category, root_cause, explanation,
                     model_version, status, operator_note, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    alert_rows,
                )
        return len(alert_rows)

    def register_model(
        self,
        model_version: str,
        training_rows: int,
        feature_schema: list[str] | tuple[str, ...],
        metrics: dict[str, Any],
    ) -> None:
        """Record model version, schema, and evaluation metrics in model_registry."""
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_registry
                (model_version, trained_at, training_rows, feature_schema, metrics_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    model_version,
                    now_iso,
                    int(training_rows),
                    json.dumps(list(feature_schema)),
                    json.dumps(metrics),
                ),
            )

    def list_stations(self) -> list[dict[str, Any]]:
        """List all stations with observation counts and anomaly totals."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    r.station_id,
                    COUNT(*) AS observation_count,
                    MIN(r.timestamp) AS first_observation,
                    MAX(r.timestamp) AS last_observation,
                    COALESCE(SUM(a.is_anomaly), 0) AS anomaly_count
                FROM raw_observations r
                LEFT JOIN anomaly_results a
                    ON r.station_id = a.station_id AND r.timestamp = a.timestamp
                GROUP BY r.station_id
                ORDER BY r.station_id
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_raw_observations(self, station_id: str | None = None) -> list[dict[str, Any]]:
        """Retrieve immutable raw observations."""
        query = "SELECT * FROM raw_observations"
        params: list[Any] = []
        if station_id:
            query += " WHERE station_id = ?"
            params.append(station_id)
        query += " ORDER BY station_id, timestamp"
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def query_observations(self, station_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        """Return latest observations joined with anomaly results and imputed estimates."""
        clauses: list[str] = []
        params: list[Any] = []
        if station_id:
            clauses.append("r.station_id = ?")
            params.append(station_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM (
                SELECT
                    r.station_id,
                    r.timestamp,
                    r.temperature_c,
                    r.pressure_hpa,
                    r.relative_humidity_pct,
                    COALESCE(a.is_anomaly, 0) AS is_anomaly,
                    COALESCE(a.anomaly_score, 0.0) AS anomaly_score,
                    COALESCE(a.confidence, 1.0) AS confidence,
                    COALESCE(a.severity, 'none') AS severity,
                    COALESCE(a.probable_category, 'normal') AS probable_category,
                    COALESCE(a.root_cause, 'NORMAL') AS root_cause,
                    COALESCE(a.explanation, '') AS explanation,
                    a.imputed_temperature_c,
                    a.imputed_pressure_hpa,
                    a.imputed_relative_humidity_pct
                FROM raw_observations r
                LEFT JOIN anomaly_results a
                    ON r.station_id = a.station_id AND r.timestamp = a.timestamp
                {where_sql}
                ORDER BY r.timestamp DESC
                LIMIT ?
            ) sub
            ORDER BY sub.timestamp ASC
        """
        params.append(limit)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def query_alerts(
        self,
        station_id: str | None = None,
        severity: str | None = None,
        status: str | None = None,
        category: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        live_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AlertRecord]:
        """Query alerts with optional station, severity, status, category, live_only, and date filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if station_id:
            clauses.append("station_id = ?")
            params.append(station_id)
        if severity:
            clauses.append("LOWER(severity) = LOWER(?)")
            params.append(severity)
        if status:
            clauses.append("LOWER(status) = LOWER(?)")
            params.append(status)
        if category:
            clauses.append("(LOWER(probable_category) = LOWER(?) OR LOWER(root_cause) = LOWER(?))")
            params.extend([category, category])
        if start_time:
            clauses.append("timestamp >= ?")
            params.append(start_time)
        if end_time:
            clauses.append("timestamp <= ?")
            params.append(end_time)
        if live_only:
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM raw_observations ro "
                "WHERE ro.station_id = alerts.station_id AND ro.timestamp = alerts.timestamp "
                "AND ro.source_name = 'aws_anomaly_benchmark_2025.csv')"
            )

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM alerts
            {where_sql}
            ORDER BY
                CASE WHEN EXISTS (
                    SELECT 1 FROM raw_observations ro
                    WHERE ro.station_id = alerts.station_id AND ro.timestamp = alerts.timestamp
                    AND ro.source_name = 'aws_anomaly_benchmark_2025.csv'
                ) THEN 1 ELSE 0 END ASC,
                created_at DESC,
                timestamp DESC,
                alert_id DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [self._row_to_alert(r) for r in rows]

    @staticmethod
    def _row_to_alert(r: sqlite3.Row) -> AlertRecord:
        return AlertRecord(
            alert_id=int(r["alert_id"]),
            station_id=str(r["station_id"]),
            timestamp=str(r["timestamp"]),
            affected_parameters=_normalize_string_list(r["affected_parameters"]),
            observed_values=json.loads(str(r["observed_values"])),
            imputed_values=json.loads(str(r["imputed_values"])),
            anomaly_score=float(r["anomaly_score"]),
            confidence=float(r["confidence"]),
            severity=str(r["severity"]),
            probable_category=str(r["probable_category"]),
            root_cause=str(r["root_cause"]),
            explanation=str(r["explanation"]),
            model_version=str(r["model_version"]),
            status=str(r["status"]),
            operator_note=str(r["operator_note"]),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )

    def update_alert_status(
        self,
        alert_id: int,
        new_status: AlertStatus | str,
        operator_note: str | None = None,
    ) -> AlertRecord:
        """Transition alert status following FSD lifecycle rules and persist operator notes."""
        target_status = (
            new_status
            if isinstance(new_status, AlertStatus)
            else AlertStatus(str(new_status).lower())
        )
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            if row is None:
                raise KeyError(f"Alert {alert_id} not found.")
            current_status = AlertStatus(str(row["status"]).lower())
            if target_status != current_status and target_status not in VALID_ALERT_TRANSITIONS[current_status]:
                raise ValueError(
                    f"Invalid alert status transition from '{current_status.value}' to '{target_status.value}'."
                )
            note = str(row["operator_note"]) if operator_note is None else operator_note
            now_iso = datetime.now(UTC).isoformat()
            conn.execute(
                "UPDATE alerts SET status = ?, operator_note = ?, updated_at = ? WHERE alert_id = ?",
                (target_status.value, note, now_iso, alert_id),
            )
            r = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
            assert r is not None
        return self._row_to_alert(r)

    def export_alerts_csv(
        self,
        station_id: str | None = None,
        severity: str | None = None,
        status: str | None = None,
        category: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        live_only: bool = False,
    ) -> str:
        """Export filtered alerts to CSV preserving original observed values and detection metadata."""
        alerts = self.query_alerts(
            station_id=station_id,
            severity=severity,
            status=status,
            category=category,
            start_time=start_time,
            end_time=end_time,
            live_only=live_only,
            limit=10000,
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "alert_id",
                "station_id",
                "timestamp",
                "severity",
                "probable_category",
                "root_cause",
                "anomaly_score",
                "confidence",
                "affected_parameters",
                "observed_temperature_c",
                "observed_pressure_hpa",
                "observed_relative_humidity_pct",
                "imputed_temperature_c",
                "imputed_pressure_hpa",
                "imputed_relative_humidity_pct",
                "status",
                "operator_note",
                "model_version",
                "explanation",
            ]
        )
        for a in alerts:
            writer.writerow(
                [
                    a.alert_id,
                    a.station_id,
                    a.timestamp,
                    a.severity,
                    a.probable_category,
                    a.root_cause,
                    a.anomaly_score,
                    a.confidence,
                    ",".join(a.affected_parameters),
                    a.observed_values.get("temperature_c"),
                    a.observed_values.get("pressure_hpa"),
                    a.observed_values.get("relative_humidity_pct"),
                    a.imputed_values.get("temperature_c"),
                    a.imputed_values.get("pressure_hpa"),
                    a.imputed_values.get("relative_humidity_pct"),
                    a.status,
                    a.operator_note,
                    a.model_version,
                    a.explanation,
                ]
            )
        return buf.getvalue()

    def get_latest_model_metrics(self) -> dict[str, Any]:
        """Return the latest registered model metadata and evaluation metrics."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_registry ORDER BY trained_at DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return {}
        return {
            "model_version": str(row["model_version"]),
            "trained_at": str(row["trained_at"]),
            "training_rows": int(row["training_rows"]),
            "feature_schema": json.loads(str(row["feature_schema"])),
            "metrics": json.loads(str(row["metrics_json"])),
        }
