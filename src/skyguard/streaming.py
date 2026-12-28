"""Real-time sliding-window streaming telemetry processor for SkyGuard AI."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from skyguard.config import RootCause
from skyguard.detector import DetectionResult, SkyGuardDetector


@dataclass(frozen=True)
class StreamStats:
    """Latency and alert summary for a streaming session."""

    total_processed: int
    total_alerts: int
    mean_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float


class RealTimeStreamEngine:
    """Processes incoming AWS observations one-by-one using a bounded rolling buffer."""

    def __init__(self, detector: SkyGuardDetector, window_hours: int = 72) -> None:
        if not detector.is_fitted:
            raise ValueError("SkyGuardDetector must be fitted before creating RealTimeStreamEngine.")
        self.detector = detector
        self.window_hours = max(24, window_hours)
        self._buffer: deque[dict[str, Any]] = deque(maxlen=self.window_hours)
        self._latencies_ms: list[float] = []
        self._alerts: list[DetectionResult] = []
        self._lock = threading.RLock()

    def warm_up(self, history_df: pd.DataFrame) -> None:
        """Pre-populate the rolling window with recent clean historical observations."""
        records = history_df.tail(self.window_hours).to_dict(orient="records")
        with self._lock:
            for row in records:
                self._buffer.append(dict(row))

    def process_observation(
        self,
        observation: dict[str, Any] | pd.Series,
        compute_shap_on_alert: bool = True,
    ) -> tuple[DetectionResult, float]:
        """Ingest one real-time AWS observation using ADTCD anti-self-poisoning clean buffering."""
        t0 = time.perf_counter()
        row_dict = observation.to_dict() if isinstance(observation, pd.Series) else dict(observation)
        with self._lock:
            eval_df = pd.DataFrame([*list(self._buffer), row_dict])
            result = self.detector.predict_last_row(
                eval_df, compute_shap_on_alert=compute_shap_on_alert
            )
            buffered_row = dict(row_dict)
            # ADTCD (IEEE IoT-J 2023): replace point/comm corruptions with self-healed values in buffer
            # so -999.9 or +55 C spikes never poison rolling stats, while keeping frozen/drift streaks intact.
            if result.is_anomaly and result.root_cause in (
                RootCause.COMMUNICATION_ERROR,
                RootCause.SENSOR_SPIKE,
                RootCause.MULTIVARIATE_FAULT,
            ):
                buffered_row["temp"] = result.imputed_temp
                buffered_row["pres"] = result.imputed_pres
                buffered_row["rhum"] = result.imputed_rhum
            self._buffer.append(buffered_row)

            latency_ms = (time.perf_counter() - t0) * 1000.0
            self._latencies_ms.append(latency_ms)
            if result.is_anomaly:
                self._alerts.append(result)
            return result, round(latency_ms, 2)

    def stream_dataframe(
        self,
        stream_df: pd.DataFrame,
        compute_shap_on_alert: bool = True,
    ) -> tuple[list[DetectionResult], StreamStats]:
        """Simulate a live AWS stream over a DataFrame and return all results and timing stats."""
        results: list[DetectionResult] = []
        for _, row in stream_df.iterrows():
            res, _ = self.process_observation(row, compute_shap_on_alert=compute_shap_on_alert)
            results.append(res)
        return results, self.get_stats()

    def get_latencies_snapshot(self) -> list[float]:
        """Return a thread-safe copy of recorded per-observation latencies (ms)."""
        with self._lock:
            return list(self._latencies_ms)

    def get_stats(self) -> StreamStats:
        """Compute latency percentiles and alert totals for processed observations."""
        with self._lock:
            if not self._latencies_ms:
                return StreamStats(0, 0, 0.0, 0.0, 0.0)
            arr = np.asarray(self._latencies_ms, dtype=float)
            alert_count = len(self._alerts)
        return StreamStats(
            total_processed=len(arr),
            total_alerts=alert_count,
            mean_latency_ms=round(float(arr.mean()), 2),
            p95_latency_ms=round(float(np.percentile(arr, 95)), 2),
            max_latency_ms=round(float(arr.max()), 2),
        )
