from __future__ import annotations
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

class TransitModelPredictor:
    def __init__(self,model_path: Path,task_name: str,target_column: str) -> None:
        self.task_name = task_name
        self.target_column = target_column
        self._pipeline: Pipeline = joblib.load(model_path)
        self._required_features: list[str] = self._resolve_required_features()

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._validate_payload(payload)
        frame = self._build_dataframe([payload])
        raw_prediction = float(self._pipeline.predict(frame)[0])

        return self._build_response(
            prediction=raw_prediction,
            input_feature_count=len(frame.columns),
            batch_size=1,
        )

    def predict_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not payloads:
            raise ValueError("payloads must contain at least one observation.")

        for index, payload in enumerate(payloads):
            try:
                self._validate_payload(payload)
            except ValueError as error:
                raise ValueError(f"Observation at index {index} is invalid: {error}") from error

        frame = self._build_dataframe(payloads)
        raw_predictions = self._pipeline.predict(frame).astype(float)

        return [
            self._build_response(
                prediction=float(raw_predictions[i]),
                input_feature_count=len(frame.columns),
                batch_size=len(payloads),
            )
            for i in range(len(payloads))
        ]

    def required_features(self) -> list[str]:
        return list(self._required_features)

    def _resolve_required_features(self) -> list[str]:
        preprocessor = self._pipeline.named_steps["preprocessor"]
        return list(preprocessor.feature_names_in_)

    def _validate_payload(self, payload: dict[str, Any]) -> None:
        missing = [f for f in self._required_features if f not in payload]
        if missing:
            raise ValueError(
                f"Missing required features for '{self.task_name}': {missing}"
            )

    def _build_dataframe(self, payloads: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(payloads)[self._required_features]

    def _build_response(
        self,
        prediction: float,
        input_feature_count: int,
        batch_size: int
    ) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "target_column": self.target_column,
            "prediction": {
                self.target_column: round(prediction, 4),
            },
            "model_meta": {
                "input_feature_count": input_feature_count,
                "batch_size": batch_size,
            }
        }
