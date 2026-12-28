"""Chronological evaluation protocol (PRD section 9 & TAD section 10) including PR-AUC and baseline comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from skyguard.config import CORE_PARAMETERS, PhysicsBounds, RootCause


@dataclass(frozen=True)
class EvaluationSummary:
    """Comprehensive chronological evaluation metrics and threshold-baseline comparison."""

    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    false_positive_rate_clean: float
    confusion: dict[str, int]
    per_category_metrics: dict[str, dict[str, float]]
    mean_detection_delay_hours: float
    weather_false_alarms: int
    weather_event_hours: int
    baseline_comparison: dict[str, float]
    mcc: float = 0.0
    f05: float = 0.0
    f2: float = 0.0
    prc_random_baseline: float = 0.0
    pr_auc_lift: float = 0.0
    event_recall: float = 0.0
    event_precision: float = 0.0
    event_f1: float = 0.0
    oneliner_f1: float = 0.0


def run_threshold_rolling_baseline(
    df: pd.DataFrame,
    bounds: PhysicsBounds | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple threshold + 24h 3-sigma rolling baseline required by TAD section 10."""
    bounds = bounds or PhysicsBounds()
    work = df.copy().reset_index(drop=True)
    scores = np.zeros(len(work), dtype=float)
    preds = np.zeros(len(work), dtype=int)

    for col, vmin, vmax in (
        ("temp", bounds.temp_min_c, bounds.temp_max_c),
        ("pres", bounds.pres_min_hpa, bounds.pres_max_hpa),
        ("rhum", bounds.rhum_min_pct, bounds.rhum_max_pct),
    ):
        s = pd.to_numeric(work[col], errors="coerce")
        invalid = s.isna() | (s < vmin) | (s > vmax)
        safe = s.ffill().bfill().fillna(0.0)
        rmean = safe.rolling(24, min_periods=1).mean()
        rstd = safe.rolling(24, min_periods=1).std().fillna(1.0).clip(lower=0.5)
        z = ((safe - rmean) / rstd).abs()
        col_score = np.where(invalid, 1.0, np.clip(z / 5.0, 0.0, 1.0))
        scores = np.maximum(scores, col_score)
        preds = np.maximum(preds, (invalid | (z > 3.0)).astype(int))

    return preds, scores


def evaluate_predictions(
    truth_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    bounds: PhysicsBounds | None = None,
) -> EvaluationSummary:
    """Compute PRD section 9 & TAD section 10 evaluation metrics."""
    truth = truth_df.reset_index(drop=True)
    pred = pred_df.reset_index(drop=True)

    y_true = truth["is_anomaly"].astype(int).to_numpy()
    y_pred = pred["is_anomaly_pred"].astype(int).to_numpy()
    y_score = pred["anomaly_score"].astype(float).to_numpy()

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr_clean = float(fp / max(1, fp + tn))

    roc_auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0

    # Per-category precision, recall, F1, support on anomaly categories
    per_cat: dict[str, dict[str, float]] = {}
    if "true_root_cause" in truth.columns:
        cats = sorted(truth.loc[truth["is_anomaly"] == 1, "true_root_cause"].astype(str).unique().tolist())
        for cat in cats:
            t_mask = (truth["true_root_cause"].astype(str) == cat).to_numpy()
            p_mask = (pred["root_cause_pred"].astype(str) == cat).to_numpy()
            per_cat[cat] = {
                "precision": round(float(precision_score(t_mask, p_mask, zero_division=0)), 4),
                "recall": round(float(recall_score(t_mask, p_mask, zero_division=0)), 4),
                "f1": round(float(f1_score(t_mask, p_mask, zero_division=0)), 4),
                "mcc": round(float(matthews_corrcoef(t_mask, p_mask)), 4)
                if len(np.unique(t_mask)) > 1 and len(np.unique(p_mask)) > 1
                else 0.0,
                "support": float(int(t_mask.sum())),
            }

    # Streaming detection delay (hours from episode onset to first alert)
    delays: list[float] = []
    if "episode_id" in truth.columns:
        anom_eps = truth.loc[truth["is_anomaly"] == 1, "episode_id"].dropna().astype(str)
        for ep in anom_eps[anom_eps != ""].unique():
            ep_idx = truth.index[(truth["episode_id"].astype(str) == ep) & (truth["is_anomaly"] == 1)].tolist()
            if not ep_idx:
                continue
            detected_idx = [idx for idx in ep_idx if y_pred[idx] == 1]
            if detected_idx:
                delays.append(float(detected_idx[0] - ep_idx[0]))

    we_mask = (
        truth["true_root_cause"].astype(str) == RootCause.GENUINE_WEATHER_EVENT.value
        if "true_root_cause" in truth.columns
        else pd.Series(False, index=truth.index)
    )
    weather_false_alarms = int(pred.loc[we_mask, "is_anomaly_pred"].sum()) if we_mask.any() else 0

    # Baseline comparison (TAD section 10)
    b_pred, b_score = run_threshold_rolling_baseline(truth, bounds=bounds)
    b_weather_fa = int(b_pred[we_mask.to_numpy()].sum()) if we_mask.any() else 0
    baseline_comparison: dict[str, float] = {
        "baseline_precision": round(float(precision_score(y_true, b_pred, zero_division=0)), 4),
        "baseline_recall": round(float(recall_score(y_true, b_pred, zero_division=0)), 4),
        "baseline_f1": round(float(f1_score(y_true, b_pred, zero_division=0)), 4),
        "baseline_pr_auc": round(float(average_precision_score(y_true, b_score)), 4) if len(np.unique(y_true)) > 1 else 0.0,
        "baseline_weather_false_alarms": float(b_weather_fa),
    }

    pos_rate = float(np.mean(y_true)) if len(y_true) > 0 else 0.0
    mcc = (
        float(matthews_corrcoef(y_true, y_pred))
        if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1
        else 0.0
    )
    f05 = float(fbeta_score(y_true, y_pred, beta=0.5, zero_division=0))
    f2 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))
    pr_lift = (pr_auc / pos_rate) if pos_rate > 1e-6 else 0.0

    # Wu & Keogh (IEEE ICDE/TKDE 2022) episode/event-level evaluation & universal one-liner check
    detected_eps = 0
    total_eps = 0
    if "episode_id" in truth.columns:
        anom_eps = truth.loc[truth["is_anomaly"] == 1, "episode_id"].dropna().astype(str)
        unique_eps = [ep for ep in anom_eps[anom_eps != ""].unique()]
        total_eps = len(unique_eps)
        for ep in unique_eps:
            ep_idx = truth.index[(truth["episode_id"].astype(str) == ep) & (truth["is_anomaly"] == 1)].tolist()
            if ep_idx and any(y_pred[idx] == 1 for idx in ep_idx):
                detected_eps += 1
    ev_recall = float(detected_eps / max(1, total_eps)) if total_eps > 0 else float(recall_score(y_true, y_pred, zero_division=0))

    # Count contiguous predicted anomaly runs vs overlaps with y_true
    pred_runs: list[tuple[int, int]] = []
    in_run = False
    run_start = 0
    for idx_i, flag in enumerate(y_pred):
        if flag == 1 and not in_run:
            in_run = True
            run_start = idx_i
        elif flag == 0 and in_run:
            pred_runs.append((run_start, idx_i - 1))
            in_run = False
    if in_run:
        pred_runs.append((run_start, len(y_pred) - 1))
    hit_runs = sum(1 for a, b in pred_runs if y_true[a : b + 1].any())
    ev_prec = float(hit_runs / max(1, len(pred_runs))) if pred_runs else 0.0
    ev_f1 = (2.0 * ev_prec * ev_recall / (ev_prec + ev_recall)) if (ev_prec + ev_recall) > 0.0 else 0.0

    # Universal 1-line diff check (Wu & Keogh Eq. 3): max over parameters of |diff(TS)| > 4 * rolling_std(|diff|)
    one_pred = np.zeros(len(truth), dtype=int)
    for col in CORE_PARAMETERS:
        s = pd.to_numeric(truth[col], errors="coerce").ffill().bfill().fillna(0.0)
        d1 = s.diff(1).abs().fillna(0.0)
        th = d1.rolling(24, min_periods=1).mean() + 4.0 * d1.rolling(24, min_periods=1).std().fillna(0.5).clip(lower=0.5)
        one_pred = np.maximum(one_pred, (d1 > th).astype(int))
    one_f1 = float(f1_score(y_true, one_pred, zero_division=0))
    baseline_comparison["oneliner_diff_f1"] = round(one_f1, 4)

    return EvaluationSummary(
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        roc_auc=round(roc_auc, 4),
        pr_auc=round(pr_auc, 4),
        false_positive_rate_clean=round(fpr_clean, 5),
        confusion={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        per_category_metrics=per_cat,
        mean_detection_delay_hours=round(float(np.mean(delays)), 2) if delays else 0.0,
        weather_false_alarms=weather_false_alarms,
        weather_event_hours=int(we_mask.sum()),
        baseline_comparison=baseline_comparison,
        mcc=round(mcc, 4),
        f05=round(f05, 4),
        f2=round(f2, 4),
        prc_random_baseline=round(pos_rate, 5),
        pr_auc_lift=round(pr_lift, 2),
        event_recall=round(ev_recall, 4),
        event_precision=round(ev_prec, 4),
        event_f1=round(ev_f1, 4),
        oneliner_f1=round(one_f1, 4),
    )


def summarize_station_health(pred_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate health & quality metrics grouped by station_id (F-14 / F-17)."""
    summaries: list[dict[str, Any]] = []
    for sid, grp in pred_df.groupby("station"):
        anom_cnt = int(grp["is_anomaly_pred"].sum())
        total = len(grp)
        missing_cnt = int(grp[list(CORE_PARAMETERS)].isna().any(axis=1).sum())
        summaries.append(
            {
                "station_id": str(sid),
                "total_observations": total,
                "anomaly_count": anom_cnt,
                "anomaly_rate_pct": round(100.0 * anom_cnt / max(1, total), 2),
                "missing_count": missing_cnt,
                "latest_timestamp": str(grp["time"].iloc[-1]),
            }
        )
    return summaries
