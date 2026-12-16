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
    """Wraps ``shap.TreeExplainer`` with local-accuracy verification and multi-class cause XAI."""

    def __init__(
        self,
        tree_model: Any,
        feature_names: tuple[str, ...] = FEATURE_COLUMNS,
        cause_model: Any | None = None,
    ) -> None:
        import shap

        self.feature_names = list(feature_names)
        self._explainer = shap.TreeExplainer(tree_model)
        self._cause_explainer = shap.TreeExplainer(cause_model) if cause_model is not None else None
        self._cause_classes = (
            [str(c) for c in getattr(cause_model, "classes_", [])]
            if cause_model is not None
            else []
        )

    def get_base_value(self) -> float:
        """Return the baseline expected prediction phi_0 = E[f(z)] (Lundberg 2017 Eq. 9)."""
        exp = getattr(self._explainer, "expected_value", 0.0)
        arr = np.asarray(exp, dtype=float).ravel()
        return float(arr[1] if len(arr) > 1 else arr[0]) if len(arr) else 0.0

    def explain_row(self, feature_row: pd.DataFrame | np.ndarray, top_k: int = 5) -> list[FeatureContribution]:
        """Return the top ``top_k`` SHAP drivers pushing toward anomaly for one observation."""
        if isinstance(feature_row, pd.DataFrame):
            values_arr = feature_row[self.feature_names].to_numpy(dtype=float)
        else:
            values_arr = np.asarray(feature_row, dtype=float).reshape(1, -1)

        raw_shap = self._explainer.shap_values(values_arr)
        row_shap = self._extract_class_row(raw_shap, class_index=1)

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

    def explain_cause_row(
        self,
        feature_row: pd.DataFrame | np.ndarray,
        target_cause: str,
        top_k: int = 3,
    ) -> list[FeatureContribution]:
        """Return class-specific TreeSHAP drivers for a predicted root cause (Lundberg 2020)."""
        if self._cause_explainer is None or target_cause not in self._cause_classes:
            return self.explain_row(feature_row, top_k=top_k)
        c_idx = self._cause_classes.index(target_cause)
        if isinstance(feature_row, pd.DataFrame):
            values_arr = feature_row[self.feature_names].to_numpy(dtype=float)
        else:
            values_arr = np.asarray(feature_row, dtype=float).reshape(1, -1)
        raw_shap = self._cause_explainer.shap_values(values_arr)
        row_shap = self._extract_class_row(raw_shap, class_index=c_idx)
        order = np.argsort(np.abs(row_shap))[::-1][:top_k]
        return [
            FeatureContribution(
                feature=self.feature_names[int(idx)],
                display_name=FEATURE_DISPLAY_NAMES.get(self.feature_names[int(idx)], self.feature_names[int(idx)]),
                value=float(values_arr[0, int(idx)]),
                shap_value=float(row_shap[int(idx)]),
            )
            for idx in order
        ]

    @staticmethod
    def _extract_class_row(raw_shap: Any, class_index: int) -> np.ndarray:
        if isinstance(raw_shap, list):
            pick = class_index if class_index < len(raw_shap) else 0
            return np.asarray(np.asarray(raw_shap[pick], dtype=float)[0], dtype=float)
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            pick = class_index if class_index < arr.shape[2] else 0
            return np.asarray(arr[0, :, pick], dtype=float)
        if arr.ndim == 2:
            return np.asarray(arr[0], dtype=float)
        return np.asarray(arr.ravel(), dtype=float)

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

    def check_local_accuracy(self, feature_row: pd.DataFrame | np.ndarray, predicted_prob: float) -> float:
        """Verify Lundberg (2017/2020) local accuracy |phi_0 + sum(phi_i) - f(x)|."""
        shap_vec = self.explain_batch(
            feature_row if isinstance(feature_row, pd.DataFrame) else pd.DataFrame(
                np.asarray(feature_row, dtype=float).reshape(1, -1), columns=self.feature_names
            )
        )[0]
        reconstructed = self.get_base_value() + float(np.sum(shap_vec))
        return abs(reconstructed - float(predicted_prob))

    @staticmethod
    def format_explanation(contributions: list[FeatureContribution]) -> str:
        """Format top SHAP contributors into a concise meteorological diagnostic string."""
        parts: list[str] = []
        for c in contributions[:3]:
            direction = "+" if c.shap_value >= 0 else ""
            parts.append(f"{c.display_name}={c.value:.2f} (SHAP {direction}{c.shap_value:.3f})")
        return "; ".join(parts)
