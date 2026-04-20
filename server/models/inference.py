from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from services import get_logger
from models.config import (
    ARRIVAL_MODEL_ENV_KEY,
    ARRIVAL_MODEL_FILENAME,
    ARRIVAL_TASK_NAME,
    ARRIVAL_TARGET_COLUMN,
    ARTIFACTS_DIRNAME,
    CROWD_MODEL_ENV_KEY,
    CROWD_MODEL_FILENAME,
    CROWD_TASK_NAME,
    CROWD_TARGET_COLUMN,
    CROWDING_MODEL_ENV_KEY,
    CROWDING_MODEL_FILENAME,
    CROWDING_TASK_NAME,
    CROWDING_TARGET_COLUMN,
    INFERENCE_LOGGER_NAME,
    PREDICTION_ROUND_DECIMALS,
    TRAINED_MODELS_DIRNAME,
)

class TransitModelPredictor:
    def __init__(self,model_path: Path,task_name: str,target_column: str) -> None:
        self.logger = get_logger(INFERENCE_LOGGER_NAME)
        self.task_name = task_name
        self.target_column = target_column
        self._pipeline: Pipeline = joblib.load(model_path)
        self._required_features: list[str] = self._resolve_required_features()
        self._label_encoder: LabelEncoder | None = getattr(self._pipeline, "label_encoder", None)
        self.logger.info("Loaded model for task=%s from %s", task_name, model_path)

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._validate_payload(payload)
        frame = self._build_dataframe([payload])
        raw_prediction = self._pipeline.predict(frame)[0]
        prediction = self._decode_prediction(raw_prediction)

        self.logger.info(
            "Prediction completed for task=%s target=%s",
            self.task_name,
            self.target_column
        )

        return self._build_response(
            prediction=prediction,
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
        raw_predictions = self._pipeline.predict(frame)
        decoded_predictions = [self._decode_prediction(item) for item in raw_predictions]

        self.logger.info(
            "Batch prediction completed for task=%s batch_size=%d",
            self.task_name,
            len(payloads)
        )

        return [
            self._build_response(
                prediction=decoded_predictions[i],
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
        prediction: float | str,
        input_feature_count: int,
        batch_size: int
    ) -> dict[str, Any]:
        if isinstance(prediction, (float, np.floating)):
            value = round(float(prediction), PREDICTION_ROUND_DECIMALS)
        else:
            value = str(prediction)
        return {
            "task_name": self.task_name,
            "target_column": self.target_column,
            "prediction": {
                self.target_column: value,
            },
            "model_meta": {
                "input_feature_count": input_feature_count,
                "batch_size": batch_size,
            }
        }

    def _decode_prediction(self, raw_prediction: Any) -> float | str:
        if self._label_encoder is None:
            return float(raw_prediction)

        prediction_value = int(raw_prediction)
        return str(self._label_encoder.inverse_transform([prediction_value])[0])

def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(env_key: str, fallback: Path) -> Path:
    raw_value = os.getenv(env_key)
    if not raw_value:
        return fallback
    return Path(raw_value).expanduser().resolve()


@lru_cache(maxsize=1)
def get_arrival_predictor() -> TransitModelPredictor:
    root = _default_project_root()
    model_path = _resolve_path(
        ARRIVAL_MODEL_ENV_KEY,
        root / ARTIFACTS_DIRNAME / TRAINED_MODELS_DIRNAME / ARRIVAL_MODEL_FILENAME
    )
    return TransitModelPredictor(
        model_path=model_path,
        task_name=ARRIVAL_TASK_NAME,
        target_column=ARRIVAL_TARGET_COLUMN
    )


@lru_cache(maxsize=1)
def get_crowd_predictor() -> TransitModelPredictor:
    root = _default_project_root()
    model_path = _resolve_path(
        CROWD_MODEL_ENV_KEY,
        root / ARTIFACTS_DIRNAME / TRAINED_MODELS_DIRNAME / CROWD_MODEL_FILENAME
    )
    return TransitModelPredictor(
        model_path=model_path,
        task_name=CROWD_TASK_NAME,
        target_column=CROWD_TARGET_COLUMN
    )


@lru_cache(maxsize=1)
def get_crowding_predictor() -> TransitModelPredictor:
    root = _default_project_root()
    model_path = _resolve_path(
        CROWDING_MODEL_ENV_KEY,
        root / ARTIFACTS_DIRNAME / TRAINED_MODELS_DIRNAME / CROWDING_MODEL_FILENAME
    )
    return TransitModelPredictor(
        model_path=model_path,
        task_name=CROWDING_TASK_NAME,
        target_column=CROWDING_TARGET_COLUMN
    )
