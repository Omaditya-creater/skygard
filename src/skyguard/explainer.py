"""Explainable AI (SHAP TreeExplainer) module for SkyGuard AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from skyguard.features import FEATURE_COLUMNS, FEATURE_DISPLAY_NAMES


@dataclass(frozen=True)
class FeatureContribution:
    """Single SHAP feature attribution for a detected anomaly."""

    feature: str
    display_name: str
    value: float
    shap_value: float


class SkyGuardExplainer:
    """Wraps ``shap.TreeExplainer`` to produce fast, human-readable anomaly explanations."""

    def __init__(self, tree_model: Any, feature_names: tuple[str, ...] = FEATURE_COLUMNS) -> None:
        import shap

        self.feature_names = list(feature_names)
        self._explainer = shap.TreeExplainer(tree_model)

    def explain_row(self, feature_row: pd.DataFrame | np.ndarray, top_k: int = 5) -> list[FeatureContribution]:
        """Return the top ``top_k`` SHAP drivers pushing toward anomaly for one observation."""
        if isinstance(feature_row, pd.DataFrame):
            values_arr = feature_row[self.feature_names].to_numpy(dtype=float)
        else:
            values_arr = np.asarray(feature_row, dtype=float).reshape(1, -1)

        raw_shap = self._explainer.shap_values(values_arr)
        # Handle different SHAP output shapes across binary tree classifiers and shap versions:
        # - list of [class0, class1] arrays of shape (n, f)
        # - 3D ndarray of shape (n, f, 2)
        # - 2D ndarray of shape (n, f)
        if isinstance(raw_shap, list):
            arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=float)
            row_shap = arr[0]
        else:
            arr = np.asarray(raw_shap, dtype=float)
            if arr.ndim == 3:
                row_shap = arr[0, :, 1] if arr.shape[2] > 1 else arr[0, :, 0]
            elif arr.ndim == 2:
                row_shap = arr[0]
            else:
                row_shap = arr.ravel()

        order = np.argsort(np.abs(row_shap))[::-1][:top_k]
        contributions: list[FeatureContribution] = []
        for idx in order:
            fname = self.feature_names[int(idx)]
            contributions.append(
                FeatureContribution(
                    feature=fname,
                    display_name=FEATURE_DISPLAY_NAMES.get(fname, fname),
                    value=float(values_arr[0, int(idx)]),
                    shap_value=float(row_shap[int(idx)]),
                )
            )
        return contributions

    def explain_batch(self, features_df: pd.DataFrame) -> np.ndarray:
        """Compute SHAP matrix of shape (n_samples, n_features) for anomaly class."""
        values_arr = features_df[self.feature_names].to_numpy(dtype=float)
        raw_shap = self._explainer.shap_values(values_arr)
        if isinstance(raw_shap, list):
            return np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=float)
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            return arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        return arr

    @staticmethod
    def format_explanation(contributions: list[FeatureContribution]) -> str:
        """Format top SHAP contributors into a concise meteorological diagnostic string."""
        parts: list[str] = []
        for c in contributions[:3]:
            direction = "+" if c.shap_value >= 0 else ""
            parts.append(f"{c.display_name}={c.value:.2f} (SHAP {direction}{c.shap_value:.3f})")
        return "; ".join(parts)
