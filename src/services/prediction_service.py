from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from routers.schemas import TransitPredictionFeatures, UserStopInput
from services.feature_builder import FeatureBuilder, FeatureBuilderConfig


@dataclass(slots=True)
class PredictionModels:
    arrival_model: object
    crowd_model: object


@dataclass(slots=True)
class PredictionResult:
    predicted_delay_min: float
    predicted_passengers_waiting: float
    confidence_score: float


@dataclass(slots=True)
class PredictionServiceConfig:
    """
    Description
    -----------
    Configuration for model artifact and dataset locations.

    Parameters
    ----------
    master_data_path : Path
        Master dataset path for feature fallback.
    arrival_model_path : Path
        Serialized arrival-delay model path.
    crowd_model_path : Path
        Serialized crowd-estimation model path.

    Returns
    -------
    None
    """

    master_data_path: Path
    arrival_model_path: Path
    crowd_model_path: Path


class PredictionService:
    """
    Description
    -----------
    Unified inference service for both transit models.

    Parameters
    ----------
    config : PredictionServiceConfig
        Paths used to initialize feature builder and model loading.

    Returns
    -------
    None
    """

    ARRIVAL_MODEL_NAME = "arrival_delay_model"
    CROWD_MODEL_NAME = "crowd_estimation_model"

    def __init__(self, config: PredictionServiceConfig) -> None:
        self._config = config
        self._feature_builder = FeatureBuilder(
            FeatureBuilderConfig(master_data_path=config.master_data_path)
        )
        self._models = self._load_models(config)

    def build_features(self, request: UserStopInput) -> TransitPredictionFeatures:
        """
        Description
        -----------
        Build full model-ready features for a prediction request.

        Parameters
        ----------
        request : UserStopInput
            API input payload.

        Returns
        -------
        TransitPredictionFeatures
            Validated shared feature vector.
        """
        return self._feature_builder.build_features(request)

    def build_input_snapshot(self, features: TransitPredictionFeatures, request: UserStopInput):
        """
        Description
        -----------
        Produce compact input snapshot for response/logging.

        Parameters
        ----------
        features : TransitPredictionFeatures
            Full model-ready feature vector.
        request : UserStopInput
            Original request payload.

        Returns
        -------
        PredictionInputSnapshot
            Important inference-time fields only.
        """
        event_time = request.event_time or pd.Timestamp.now().to_pydatetime()
        return self._feature_builder.build_input_snapshot(features=features, event_time=event_time)

    def predict(self, features: TransitPredictionFeatures) -> PredictionResult:
        """
        Description
        -----------
        Run both models on the same feature vector.

        Parameters
        ----------
        features : TransitPredictionFeatures
            Shared 63-feature payload.

        Returns
        -------
        PredictionResult
            Delay and crowd predictions plus confidence heuristic.
        """
        payload = features.model_dump()
        frame = pd.DataFrame([payload])

        delay = float(self._models.arrival_model.predict(frame)[0])
        crowd = float(self._models.crowd_model.predict(frame)[0])
        confidence = self._estimate_confidence(features)

        return PredictionResult(
            predicted_delay_min=round(delay, 2),
            predicted_passengers_waiting=round(max(crowd, 0.0), 2),
            confidence_score=confidence,
        )

    @staticmethod
    def _load_models(config: PredictionServiceConfig) -> PredictionModels:
        if not config.arrival_model_path.exists():
            raise FileNotFoundError(f"Arrival model not found: {config.arrival_model_path}")
        if not config.crowd_model_path.exists():
            raise FileNotFoundError(f"Crowd model not found: {config.crowd_model_path}")

        return PredictionModels(
            arrival_model=joblib.load(config.arrival_model_path),
            crowd_model=joblib.load(config.crowd_model_path),
        )

    @staticmethod
    def _estimate_confidence(features: TransitPredictionFeatures) -> float:
        """Simple bounded confidence heuristic based on traffic/weather pressure."""
        weather_penalty = min(features.weather_severity / 10.0, 0.30)
        traffic_penalty = {
            "low": 0.02,
            "moderate": 0.06,
            "high": 0.12,
            "congested": 0.18,
        }.get(features.traffic_level, 0.10)
        headway_penalty = min(features.headway_pressure / 20.0, 0.20)
        confidence = 1.0 - (weather_penalty + traffic_penalty + headway_penalty)
        return round(max(0.1, min(1.0, confidence)), 3)


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(env_key: str, fallback: Path) -> Path:
    raw = os.getenv(env_key)
    if not raw:
        return fallback
    return Path(raw).expanduser().resolve()


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    """
    Description
    -----------
    Create a cached singleton-style prediction service instance.

    Parameters
    ----------
    None

    Returns
    -------
    PredictionService
        Shared service reused by all requests.
    """
    root = _default_project_root()
    config = PredictionServiceConfig(
        master_data_path=_resolve_path(
            "PT_MASTER_DATA_PATH",
            root / "data" / "raw" / "master_merged.csv",
        ),
        arrival_model_path=_resolve_path(
            "PT_ARRIVAL_MODEL_PATH",
            root / "artifacts" / "trained_models" / "arrival_delay_model.joblib",
        ),
        crowd_model_path=_resolve_path(
            "PT_CROWD_MODEL_PATH",
            root / "artifacts" / "trained_models" / "crowd_estimation_model.joblib",
        ),
    )
    return PredictionService(config=config)
