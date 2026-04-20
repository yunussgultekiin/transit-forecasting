from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from models.config import (
    SHAP_DIRECTION_EPSILON,
    SHAP_PREDICTION_DECIMALS,
    SHAP_TOP_N_DEFAULT,
)


class ShapExplainer:
    def __init__(self, model_path: Path, task_name: str, target_column: str) -> None:
        self.task_name = task_name
        self.target_column = target_column

        self._pipeline: Pipeline = joblib.load(model_path)
        self._preprocessor = self._pipeline.named_steps["preprocessor"]
        self._xgb_model = self._pipeline.named_steps["model"]
        self._required_features: list[str] = list(self._preprocessor.feature_names_in_)
        self._transformed_feature_names: list[str] = [
            str(name) for name in self._preprocessor.get_feature_names_out()
        ]
        self._explainer = shap.TreeExplainer(self._xgb_model)

    def explain_single(
        self,
        payload: dict[str, Any],
        top_n: int = SHAP_TOP_N_DEFAULT,
    ) -> dict[str, Any]:
        self._validate_payload(payload)
        raw_frame = self._build_raw_dataframe([payload])
        transformed_array = self._transform(raw_frame)
        shap_values = self._explainer.shap_values(transformed_array)

        return self._build_response(
            raw_frame=raw_frame,
            shap_values=self._select_shap_row(shap_values, row_index=0),
            top_n=top_n,
        )

    def explain_batch(
        self,
        payloads: list[dict[str, Any]],
        top_n: int = SHAP_TOP_N_DEFAULT,
    ) -> list[dict[str, Any]]:
        if not payloads:
            raise ValueError("payloads must contain at least one observation.")

        for index, payload in enumerate(payloads):
            try:
                self._validate_payload(payload)
            except ValueError as error:
                raise ValueError(
                    f"Observation at index {index} is invalid: {error}"
                ) from error

        raw_frame = self._build_raw_dataframe(payloads)
        transformed_array = self._transform(raw_frame)
        all_shap_values = self._explainer.shap_values(transformed_array)

        return [
            self._build_response(
                raw_frame=raw_frame.iloc[[i]],
                shap_values=self._select_shap_row(all_shap_values, row_index=i),
                top_n=top_n,
            )
            for i in range(len(payloads))
        ]

    def required_features(self) -> list[str]:
        return list(self._required_features)

    def transformed_feature_names(self) -> list[str]:
        return list(self._transformed_feature_names)

    def _validate_payload(self, payload: dict[str, Any]) -> None:
        missing = [feature for feature in self._required_features if feature not in payload]
        if missing:
            raise ValueError(
                f"Missing required features for '{self.task_name}': {missing}"
            )

    def _build_raw_dataframe(self, payloads: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(payloads)[self._required_features]

    def _transform(self, raw_frame: pd.DataFrame) -> np.ndarray:
        transformed = self._preprocessor.transform(raw_frame)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        return np.asarray(transformed, dtype=float)

    def _build_response(
        self,
        raw_frame: pd.DataFrame,
        shap_values: np.ndarray,
        top_n: int,
    ) -> dict[str, Any]:
        base_value = self._resolve_base_value()
        prediction = float(base_value + float(np.sum(shap_values)))
        ranked_indices = np.argsort(np.abs(shap_values))[::-1][:top_n]

        key_drivers = []
        for idx in ranked_indices:
            feature_name = self._extract_raw_feature_name(self._transformed_feature_names[idx])
            raw_value = raw_frame.iloc[0].get(feature_name)

            key_drivers.append(
                {
                    "label": self._humanize_feature_name(feature_name),
                    "effect": _shap_effect(float(shap_values[idx])),
                    "reason": self._build_reason_phrase(feature_name, raw_value),
                    "value": self._format_feature_value(raw_value),
                }
            )

        summary = self._build_summary(key_drivers)

        return {
            "task_name": self.task_name,
            "target_column": self.target_column,
            "prediction": round(prediction, SHAP_PREDICTION_DECIMALS),
            "summary": summary,
            "key_drivers": key_drivers,
        }

    def _select_shap_row(self, shap_values: Any, row_index: int) -> np.ndarray:
        if isinstance(shap_values, list):
            return np.asarray(shap_values[0][row_index], dtype=float)

        values = np.asarray(shap_values, dtype=float)

        if values.ndim == 2:
            return np.asarray(values[row_index], dtype=float)

        if values.ndim == 3:
            return np.asarray(values[row_index, :, 0], dtype=float)

        raise TypeError(f"Unsupported SHAP output shape: {values.shape}")

    def _resolve_base_value(self) -> float:
        expected_value = self._explainer.expected_value
        if isinstance(expected_value, np.ndarray):
            return float(np.asarray(expected_value).reshape(-1)[0])
        return float(expected_value)

    @staticmethod
    def _extract_raw_feature_name(transformed_name: str) -> str:
        if transformed_name.startswith("numeric__"):
            return transformed_name.replace("numeric__", "", 1)

        if transformed_name.startswith("categorical__"):
            return transformed_name.replace("categorical__", "", 1).split("_", 1)[0]

        return transformed_name

    @staticmethod
    def _humanize_feature_name(feature_name: str) -> str:
        return feature_name.replace("_", " ").title()

    @staticmethod
    def _format_feature_value(raw_value: Any) -> float | str | None:
        if raw_value is None:
            return None

        if isinstance(raw_value, float):
            return round(raw_value, 3)

        return raw_value

    @staticmethod
    def _build_reason_phrase(feature_name: str, raw_value: Any) -> str:
        if feature_name == "traffic_level" and isinstance(raw_value, str):
            return f"{raw_value.replace('_', ' ')} traffic"

        if feature_name == "weather_condition" and isinstance(raw_value, str):
            return f"{raw_value.replace('_', ' ')} weather"

        if feature_name == "departure_delay_min":
            return "the current starting delay"

        if feature_name == "minutes_to_next_bus":
            return "the gap to the next bus"

        if feature_name == "avg_occupancy_pct":
            return "current onboard load"

        if feature_name == "time_bucket":
            return "the current time of day"

        if feature_name == "stop_type":
            return "this stop type"

        return feature_name.replace("_", " ")

    @staticmethod
    def _build_summary(key_drivers: list[dict[str, Any]]) -> str:
        reasons = [item["reason"] for item in key_drivers if item.get("reason")]

        if not reasons:
            return "Main influences could not be summarized."

        if len(reasons) == 1:
            return f"Main influence: {reasons[0]}."

        return f"Main influences: {reasons[0]} and {reasons[1]}."


def _shap_effect(value: float) -> str:
    if value > SHAP_DIRECTION_EPSILON:
        return "higher"
    if value < -SHAP_DIRECTION_EPSILON:
        return "lower"
    return "neutral"