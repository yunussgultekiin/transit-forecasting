from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from routers.schemas import TransitPredictionFeatures, UserStopInput
from runtime_config import resolve_env_path, resolve_project_root
from .feature_builder import FeatureBuilder, FeatureBuilderConfig
from .errors import ContractMismatchError
from .config import MASTER_DATA_PATH_ENV_VAR
from models.config import (
    ARRIVAL_MODEL_FILE_NAME,
    ARRIVAL_MODEL_PATH_ENV_VAR,
    ARTIFACTS_DIR_NAME,
    CROWD_MODEL_FILE_NAME,
    CROWD_MODEL_PATH_ENV_VAR,
    CROWDING_MODEL_FILE_NAME,
    CROWDING_MODEL_PATH_ENV_VAR,
    MASTER_PREPROCESSED_DATA_RELATIVE_PATH,
    TRAINED_MODELS_DIR_NAME,
)

@dataclass(slots=True)
class LoadedModel:
    name: str
    pipeline: Pipeline
    required_features: list[str]
    label_encoder: Any | None = None

@dataclass(slots=True)
class PredictionModels:
    arrival_model: LoadedModel
    crowd_model: LoadedModel
    crowding_model: LoadedModel

@dataclass(slots=True)
class PredictionResult:
    predicted_delay_min: float
    predicted_passengers_waiting: float
    predicted_crowding_level: str
    confidence_score: float

@dataclass(slots=True)
class PredictionServiceConfig:
    master_data_path: Path
    arrival_model_path: Path
    crowd_model_path: Path
    crowding_model_path: Path

class PredictionService:
    ARRIVAL_MODEL_NAME = "arrival_delay_model"
    CROWD_MODEL_NAME = "crowd_estimation_model"
    CROWDING_MODEL_NAME = "crowding_level_model"

    def __init__(self, config: PredictionServiceConfig) -> None:
        self._feature_builder = FeatureBuilder(
            FeatureBuilderConfig(master_data_path=config.master_data_path)
        )
        self._models = self._load_models(config)
        self._validate_feature_contract()

    def build_features(self, request: UserStopInput) -> TransitPredictionFeatures:
        return self._feature_builder.build_features(request)

    def build_input_snapshot(self, features: TransitPredictionFeatures, request: UserStopInput):
        event_time = request.event_time or pd.Timestamp.now().to_pydatetime()
        return self._feature_builder.build_input_snapshot(features=features, event_time=event_time)

    def predict(self, features: TransitPredictionFeatures) -> PredictionResult:
        payload = features.model_dump()
        arrival_frame = self._build_model_frame(payload=payload, model=self._models.arrival_model)
        crowd_frame = self._build_model_frame(payload=payload, model=self._models.crowd_model)
        crowding_frame = self._build_model_frame(payload=payload, model=self._models.crowding_model)

        predicted_delay_min = float(self._models.arrival_model.pipeline.predict(arrival_frame)[0])
        predicted_passengers_waiting = float(self._models.crowd_model.pipeline.predict(crowd_frame)[0])
        crowding_raw = self._models.crowding_model.pipeline.predict(crowding_frame)[0]
        predicted_crowding_level = str(self._decode_prediction(crowding_raw, self._models.crowding_model))
        confidence_score = self._estimate_confidence(features)

        return PredictionResult(
            predicted_delay_min=round(predicted_delay_min, 2),
            predicted_passengers_waiting=round(max(predicted_passengers_waiting, 0.0), 2),
            predicted_crowding_level=predicted_crowding_level,
            confidence_score=confidence_score,
        )

    def _build_model_frame(self, payload: dict[str, Any], model: LoadedModel) -> pd.DataFrame:
        missing = [feature for feature in model.required_features if feature not in payload]
        if missing:
            raise ContractMismatchError(
                "Backend feature contract is incompatible with "
                f"{model.name}. Missing features: {missing}"
            )
        return pd.DataFrame([payload])[model.required_features]

    @staticmethod
    def _load_pipeline(model_name: str, model_path: Path) -> LoadedModel:
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found for {model_name}: {model_path}")

        pipeline = joblib.load(model_path)
        if not isinstance(pipeline, Pipeline):
            raise TypeError(f"Artifact at {model_path} is not a sklearn Pipeline")

        preprocessor = pipeline.named_steps["preprocessor"]
        return LoadedModel(
            name=model_name,
            pipeline=pipeline,
            required_features=list(preprocessor.feature_names_in_),
            label_encoder=getattr(pipeline, "label_encoder", None),
        )

    @classmethod
    def _load_models(cls, config: PredictionServiceConfig) -> PredictionModels:
        return PredictionModels(
            arrival_model=cls._load_pipeline(cls.ARRIVAL_MODEL_NAME, config.arrival_model_path),
            crowd_model=cls._load_pipeline(cls.CROWD_MODEL_NAME, config.crowd_model_path),
            crowding_model=cls._load_pipeline(cls.CROWDING_MODEL_NAME, config.crowding_model_path),
        )

    def _validate_feature_contract(self) -> None:
        arrival_set = set(self._models.arrival_model.required_features)
        crowd_set = set(self._models.crowd_model.required_features)
        crowding_set = set(self._models.crowding_model.required_features)
        if arrival_set != crowd_set or arrival_set != crowding_set:
            raise RuntimeError(
                "Prediction models do not share the same input feature contract."
            )

    @staticmethod
    def _decode_prediction(raw_prediction: Any, model: LoadedModel) -> float | str:
        if model.label_encoder is not None:
            return str(model.label_encoder.inverse_transform([int(raw_prediction)])[0])
        try:
            return float(raw_prediction)
        except (TypeError, ValueError):
            return str(raw_prediction)

    @staticmethod
    def _estimate_confidence(features: TransitPredictionFeatures) -> float:
        weather_penalty = min(features.weather_severity / 10.0, 0.30)
        traffic_penalty = {
            "low": 0.02,
            "moderate": 0.06,
            "high": 0.12,
            "congested": 0.18
        }.get(features.traffic_level, 0.10)
        headway_penalty = min(features.headway_pressure / 20.0, 0.20)
        confidence = 1.0 - (weather_penalty + traffic_penalty + headway_penalty)
        return round(max(0.1, min(1.0, confidence)), 3)

@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    root = resolve_project_root()
    config = PredictionServiceConfig(
        master_data_path=resolve_env_path(
            MASTER_DATA_PATH_ENV_VAR,
            root / MASTER_PREPROCESSED_DATA_RELATIVE_PATH,
        ),
        arrival_model_path=resolve_env_path(
            ARRIVAL_MODEL_PATH_ENV_VAR,
            root / ARTIFACTS_DIR_NAME / TRAINED_MODELS_DIR_NAME / ARRIVAL_MODEL_FILE_NAME,
        ),
        crowd_model_path=resolve_env_path(
            CROWD_MODEL_PATH_ENV_VAR,
            root / ARTIFACTS_DIR_NAME / TRAINED_MODELS_DIR_NAME / CROWD_MODEL_FILE_NAME,
        ),
        crowding_model_path=resolve_env_path(
            CROWDING_MODEL_PATH_ENV_VAR,
            root / ARTIFACTS_DIR_NAME / TRAINED_MODELS_DIR_NAME / CROWDING_MODEL_FILE_NAME,
        ),
    )
    return PredictionService(config=config)
