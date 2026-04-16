from __future__ import annotations
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

class ShapExplainer:
    def __init__(self,model_path: Path,task_name: str,target_column: str) -> None:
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

    def explain_single(self,payload: dict[str, Any],top_n: int = 15,) -> dict[str, Any]:
        self._validate_payload(payload)
        raw_frame = self._build_raw_dataframe([payload])
        transformed_array = self._transform(raw_frame)
        shap_values = self._explainer.shap_values(transformed_array)

        return self._build_response(
            raw_frame=raw_frame,
            shap_values=shap_values[0],
            top_n=top_n,
        )

    def explain_batch(self,payloads: list[dict[str, Any]],top_n: int = 15) -> list[dict[str, Any]]:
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
                shap_values=all_shap_values[i],
                top_n=top_n
            )
            for i in range(len(payloads))
        ]

    def required_features(self) -> list[str]:
        return list(self._required_features)

    def transformed_feature_names(self) -> list[str]:
        return list(self._transformed_feature_names)
    
    def _validate_payload(self, payload: dict[str, Any]) -> None:
        missing = [f for f in self._required_features if f not in payload]
        if missing:
            raise ValueError(
                f"Missing required features for '{self.task_name}': {missing}"
            )

    def _build_raw_dataframe(self, payloads: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(payloads)[self._required_features]

    def _transform(self, raw_frame: pd.DataFrame) -> np.ndarray:
        return self._preprocessor.transform(raw_frame)

    def _build_response(self,raw_frame: pd.DataFrame,shap_values: np.ndarray,top_n: int) -> dict[str, Any]:
        base_value: float = float(self._explainer.expected_value)
        prediction: float = float(base_value + float(np.sum(shap_values)))
        abs_shap = np.abs(shap_values)
        ranked_indices = np.argsort(abs_shap)[::-1]
        top_indices = ranked_indices[:top_n]

        top_features = [
            {
                "feature": self._transformed_feature_names[idx],
                "shap_value": round(float(shap_values[idx]), 6),
                "direction": _shap_direction(float(shap_values[idx])),
            }
            for idx in top_indices
        ]

        return {
            "task_name": self.task_name,
            "target_column": self.target_column,
            "base_value": round(base_value, 4),
            "prediction": round(prediction, 4),
            "top_features": top_features,
            "shap_meta": {
                "total_features": int(len(shap_values)),
                "features_shown": int(len(top_features)),
                "sum_of_all_shap_values": round(float(np.sum(shap_values)), 6),
            },
        }

def _shap_direction(value: float) -> str:
    if value > 1e-9:
        return "increases"
    if value < -1e-9:
        return "decreases"
    return "neutral"