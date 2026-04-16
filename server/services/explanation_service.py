from __future__ import annotations
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline
from routers.schemas import FeatureAttribution, TaskExplanationSummary, TransitPredictionFeatures

FEATURE_LABELS: dict[str, str] = {
    "avg_occupancy_pct": "occupancy",
    "headway_pressure": "headway pressure",
    "minutes_to_next_bus": "next bus gap",
    "departure_delay_min": "departure delay",
    "weather_severity": "weather severity",
    "temperature_c": "temperature",
    "feels_like_c": "feels like temperature",
    "precipitation_mm": "precipitation",
    "wind_speed_kmh": "wind speed",
    "traffic_level": "traffic",
    "speed_factor": "speed factor",
    "pf_avg_passengers_waiting": "historical waiting demand",
    "pf_max_passengers_waiting": "peak waiting demand",
    "pf_avg_passengers_boarding": "historical boarding demand",
    "passenger_demand_multiplier": "demand multiplier",
    "transit_delay_risk": "delay risk",
    "trip_progress": "trip progress",
    "scheduled_travel_time_min": "scheduled travel time",
    "distance_from_prev_km": "distance from previous stop",
    "weather_risk_x_speed": "weather-speed interaction",
    "demand_pressure_index": "demand pressure index"
}

@dataclass(slots=True)
class ExplanationServiceConfig:
    arrival_model_path: Path
    crowd_model_path: Path


@dataclass(slots=True)
class _TaskExplainer:
    model_name: str
    pipeline: Pipeline
    explainer: shap.TreeExplainer
    transformed_feature_names: list[str]

class ExplanationService:
    def __init__(self, config: ExplanationServiceConfig) -> None:
        self._arrival = self._build_task_explainer(
            model_name="arrival_delay_model",
            model_path=config.arrival_model_path,
        )
        self._crowd = self._build_task_explainer(
            model_name="crowd_estimation_model",
            model_path=config.crowd_model_path,
        )

    def summarize(
        self,
        features: TransitPredictionFeatures,
        top_n: int = 5,
    ) -> list[TaskExplanationSummary]:
        payload = features.model_dump()
        return [
            self._summarize_task(self._arrival, payload=payload, top_n=top_n),
            self._summarize_task(self._crowd, payload=payload, top_n=top_n),
        ]

    @staticmethod
    def _build_task_explainer(model_name: str, model_path: Path) -> _TaskExplainer:
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found for {model_name}: {model_path}")

        pipeline = joblib.load(model_path)
        if not isinstance(pipeline, Pipeline):
            raise TypeError(f"Artifact at {model_path} is not a sklearn Pipeline")

        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        transformed_feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

        return _TaskExplainer(
            model_name=model_name,
            pipeline=pipeline,
            explainer=shap.TreeExplainer(model),
            transformed_feature_names=transformed_feature_names,
        )

    def _summarize_task(
        self,
        task: _TaskExplainer,
        payload: dict[str, float | int | str],
        top_n: int,
    ) -> TaskExplanationSummary:
        preprocessor = task.pipeline.named_steps["preprocessor"]
        required = list(preprocessor.feature_names_in_)

        raw_frame = pd.DataFrame([payload])[required]
        transformed = preprocessor.transform(raw_frame)
        transformed_array = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)

        shap_values = task.explainer.shap_values(transformed_array)
        shap_row = np.asarray(shap_values[0])

        sorted_indices = np.argsort(np.abs(shap_row))[::-1][:top_n]
        top_features: list[FeatureAttribution] = []

        for idx in sorted_indices:
            transformed_name = task.transformed_feature_names[idx]
            raw_feature_name = self._extract_raw_feature_name(transformed_name)
            human_label = self._humanize_feature_name(raw_feature_name, transformed_name)
            raw_value = payload.get(raw_feature_name)
            impact = round(float(shap_row[idx]), 6)
            direction = (
                "increases"
                if impact > 0
                else "decreases"
                if impact < 0
                else "neutral"
            )

            top_features.append(
                FeatureAttribution(
                    feature_key=raw_feature_name,
                    feature_label=human_label,
                    impact=impact,
                    direction=direction,
                    value=self._format_feature_value(raw_value, transformed_name)
                )
            )

        return TaskExplanationSummary(
            model_name=task.model_name,
            model_label=task.model_name.replace("_", " ").title(),
            top_features=top_features
        )

    @staticmethod
    def _extract_raw_feature_name(transformed_name: str) -> str:
        name = transformed_name

        if name.startswith("numeric__"):
            return name.replace("numeric__", "", 1)

        if name.startswith("categorical__"):
            name = name.replace("categorical__", "", 1)

        traffic_prefix = "traffic_level_"
        weather_prefix = "weather_condition_"
        crowd_prefix = "pf_crowding_level_"
        precip_prefix = "precipitation_type_"
        road_prefix = "road_surface_"
        time_bucket_prefix = "time_bucket_"

        for prefix in (
            traffic_prefix,
            weather_prefix,
            crowd_prefix,
            precip_prefix,
            road_prefix,
            time_bucket_prefix
        ):
            if name.startswith(prefix):
                return prefix[:-1]

        return name

    @staticmethod
    def _humanize_feature_name(raw_feature_name: str, transformed_name: str) -> str:
        if transformed_name.startswith("categorical__traffic_level_"):
            category = transformed_name.split("categorical__traffic_level_", 1)[1]
            return f"traffic = {category.replace('_', ' ')}"

        if transformed_name.startswith("categorical__weather_condition_"):
            category = transformed_name.split("categorical__weather_condition_", 1)[1]
            return f"weather = {category.replace('_', ' ')}"

        if transformed_name.startswith("categorical__pf_crowding_level_"):
            category = transformed_name.split("categorical__pf_crowding_level_", 1)[1]
            return f"crowding level = {category.replace('_', ' ')}"

        if transformed_name.startswith("categorical__precipitation_type_"):
            category = transformed_name.split("categorical__precipitation_type_", 1)[1]
            return f"precipitation type = {category.replace('_', ' ')}"

        if transformed_name.startswith("categorical__road_surface_"):
            category = transformed_name.split("categorical__road_surface_", 1)[1]
            return f"road surface = {category.replace('_', ' ')}"

        return FEATURE_LABELS.get(raw_feature_name, raw_feature_name.replace("_", " "))

    @staticmethod
    def _format_feature_value(
        raw_value: float | int | str | None,
        transformed_name: str,
    ) -> float | str | None:
        if raw_value is None:
            if transformed_name.startswith("categorical__"):
                return "matched category"
            return None

        if isinstance(raw_value, float):
            return round(raw_value, 3)

        return raw_value

def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]

def _resolve_path(env_key: str, fallback: Path) -> Path:
    raw = os.getenv(env_key)
    if not raw:
        return fallback
    return Path(raw).expanduser().resolve()

@lru_cache(maxsize=1)
def get_explanation_service() -> ExplanationService:
    root = _default_project_root()
    config = ExplanationServiceConfig(
        arrival_model_path=_resolve_path(
            "PT_ARRIVAL_MODEL_PATH",
            root / "artifacts" / "trained_models" / "arrival_delay_model.joblib",
        ),
        crowd_model_path=_resolve_path(
            "PT_CROWD_MODEL_PATH",
            root / "artifacts" / "trained_models" / "crowd_estimation_model.joblib",
        ),
    )
    return ExplanationService(config=config)