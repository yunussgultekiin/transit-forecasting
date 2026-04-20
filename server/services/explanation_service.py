from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from routers.schemas import (
    ExplanationDriver,
    TaskExplanationSummary,
    TransitPredictionFeatures,
)
from services import get_logger
from services.config import (
    CATEGORICAL_PREFIXES,
    EXPLANATION_LOGGER_NAME,
    EXPLANATION_TOP_N_DEFAULT,
    FEATURE_LABELS,
    HIDDEN_FEATURE_KEYS,
)
from models.config import (
    ARRIVAL_MODEL_ENV_KEY,
    ARRIVAL_MODEL_FILENAME,
    ARRIVAL_TASK_NAME,
    ARTIFACTS_DIRNAME,
    CROWD_MODEL_ENV_KEY,
    CROWD_MODEL_FILENAME,
    CROWD_TASK_NAME,
    CROWDING_MODEL_ENV_KEY,
    CROWDING_MODEL_FILENAME,
    CROWDING_TASK_NAME,
    TRAINED_MODELS_DIRNAME,
)


@dataclass(slots=True)
class ExplanationServiceConfig:
    arrival_model_path: Path
    crowd_model_path: Path
    crowding_model_path: Path


@dataclass(slots=True)
class _TaskExplainer:
    model_name: str
    pipeline: Pipeline
    explainer: Any
    transformed_feature_names: list[str]
    class_labels: list[str] | None = None


@dataclass(slots=True)
class _RankedFeature:
    feature_key: str
    feature_label: str
    impact: float
    value: float | str | None = None


@dataclass(slots=True)
class _TaskSummaryDraft:
    model_name: str
    model_label: str
    ranked_features: list[_RankedFeature]


class ExplanationService:
    def __init__(self, config: ExplanationServiceConfig) -> None:
        self._logger = get_logger(EXPLANATION_LOGGER_NAME)
        self._arrival = self._build_task_explainer(
            model_name=ARRIVAL_TASK_NAME,
            model_path=config.arrival_model_path,
        )
        self._crowd = self._build_task_explainer(
            model_name=CROWD_TASK_NAME,
            model_path=config.crowd_model_path,
        )
        self._crowding = self._build_task_explainer(
            model_name=CROWDING_TASK_NAME,
            model_path=config.crowding_model_path,
        )
        self._logger.info("Explanation service initialized.")

    def summarize(
        self,
        features: TransitPredictionFeatures,
        predicted_delay_min: float,
        predicted_passengers_waiting: float,
        predicted_crowding_level: str,
        top_n: int = EXPLANATION_TOP_N_DEFAULT,
    ) -> list[TaskExplanationSummary]:
        payload = features.model_dump()
        self._logger.info("Generating SHAP summaries with top_n=%d", top_n)

        arrival_draft = self._summarize_task(
            task=self._arrival,
            payload=payload,
            top_n=top_n,
        )
        crowd_draft = self._summarize_task(
            task=self._crowd,
            payload=payload,
            top_n=top_n,
        )
        crowding_draft = self._summarize_task(
            task=self._crowding,
            payload=payload,
            top_n=top_n,
            predicted_class_label=predicted_crowding_level,
        )

        combined_summary = self._build_combined_user_summary(
            arrival_draft=arrival_draft,
            crowd_draft=crowd_draft,
            predicted_delay_min=predicted_delay_min,
            predicted_passengers_waiting=predicted_passengers_waiting,
            predicted_crowding_level=predicted_crowding_level,
        )

        return [
            TaskExplanationSummary(
                model_name="combined",
                model_label="Prediction Summary",
                title="Prediction Summary",
                summary=combined_summary,
                key_drivers=[],
            )
        ]

    def _build_combined_user_summary(
        self,
        arrival_draft: _TaskSummaryDraft,
        crowd_draft: _TaskSummaryDraft,
        predicted_delay_min: float,
        predicted_passengers_waiting: float,
        predicted_crowding_level: str,
    ) -> str:
        # Delay sentence — cite the top SHAP driver when meaningful
        top_arrival = arrival_draft.ranked_features[0] if arrival_draft.ranked_features else None
        delay_reason = self._build_reason_phrase(top_arrival) if top_arrival else None

        delay_min_rounded = max(1, int(round(predicted_delay_min)))
        plural = "s" if delay_min_rounded != 1 else ""

        if predicted_delay_min <= 0.5:
            delay_sentence = "Your bus is running on schedule."
        elif predicted_delay_min <= 3:
            if delay_reason:
                delay_sentence = (
                    f"Expect a short delay of about {delay_min_rounded} minute{plural}, "
                    f"mainly due to {delay_reason}."
                )
            else:
                delay_sentence = f"Expect a short delay of about {delay_min_rounded} minute{plural}."
        else:
            if delay_reason:
                delay_sentence = (
                    f"The bus may run about {delay_min_rounded} minutes late, "
                    f"mostly due to {delay_reason}."
                )
            else:
                delay_sentence = f"The bus may run about {delay_min_rounded} minutes late."

        # Crowd sentence
        waiting_count = max(0, int(round(predicted_passengers_waiting)))
        if waiting_count <= 4:
            crowd_sentence = "Only a few people are expected at this stop."
        elif waiting_count <= 12:
            crowd_sentence = f"Around {waiting_count} people are expected at this stop."
        else:
            crowd_sentence = (
                f"This stop may be quite busy — around {waiting_count} people are expected."
            )

        # Stop crowd sentence — combines the predicted count with the crowding classification
        waiting_count = max(0, int(round(predicted_passengers_waiting)))
        level = predicted_crowding_level.lower()

        if level == "low":
            crowd_sentence = (
                f"{'Only a few' if waiting_count <= 4 else f'Around {waiting_count}'} people "
                f"are expected at this stop, and demand looks low for this time slot."
            )
        elif level == "high":
            crowd_sentence = (
                f"Around {waiting_count} people are expected at this stop, "
                f"and demand is high so the queue may grow quickly."
            )
        else:
            crowd_sentence = (
                f"Around {waiting_count} people are expected at this stop, "
                f"which is a typical load for this time."
            )

        # Practical third sentence based on the combination of delay + crowding
        if predicted_delay_min > 3 and level == "high":
            tip = (
                "Given the delay and high stop demand, passengers may accumulate, "
                "so consider arriving a few minutes early."
            )
        elif predicted_delay_min > 3:
            tip = (
                "The delay may cause passengers to build up at the stop, "
                "so plan a bit of extra time."
            )
        elif level == "high":
            tip = "High demand means the bus may fill up quickly after it arrives."
        elif level == "low" and predicted_delay_min <= 1:
            tip = "Conditions look good overall, so this should be a smooth trip."
        else:
            tip = None

        parts = [delay_sentence, crowd_sentence]
        if tip:
            parts.append(tip)
        return " ".join(parts)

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
        class_labels = [str(item) for item in getattr(model, "classes_", [])] or None

        return _TaskExplainer(
            model_name=model_name,
            pipeline=pipeline,
            explainer=ExplanationService._build_explainer(
                model=model,
                feature_count=len(transformed_feature_names),
            ),
            transformed_feature_names=transformed_feature_names,
            class_labels=class_labels,
        )

    @staticmethod
    def _build_explainer(model: Any, feature_count: int) -> Any:
        model_name = type(model).__name__.lower()

        if hasattr(model, "get_booster") or "tree" in model_name or "forest" in model_name or "boost" in model_name:
            return shap.TreeExplainer(model)

        if hasattr(model, "coef_"):
            background = np.zeros((1, feature_count), dtype=float)
            return shap.LinearExplainer(model, background)

        background = np.zeros((1, feature_count), dtype=float)
        return shap.Explainer(model, background)

    def _summarize_task(
        self,
        task: _TaskExplainer,
        payload: dict[str, Any],
        top_n: int,
        predicted_class_label: str | None = None,
    ) -> _TaskSummaryDraft:
        preprocessor = task.pipeline.named_steps["preprocessor"]
        required = list(preprocessor.feature_names_in_)

        raw_frame = pd.DataFrame([payload])[required]
        transformed = preprocessor.transform(raw_frame)
        transformed_array = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
        transformed_array = np.asarray(transformed_array, dtype=float)

        shap_values = task.explainer.shap_values(transformed_array)
        shap_row = self._select_shap_row(
            task=task,
            shap_values=shap_values,
            predicted_class_label=predicted_class_label,
        )

        ranked_indices = np.argsort(np.abs(shap_row))[::-1]
        ranked_features: list[_RankedFeature] = []
        seen_feature_keys: set[str] = set()

        for idx in ranked_indices:
            transformed_name = task.transformed_feature_names[idx]
            transformed_value = float(transformed_array[0, idx])
            raw_feature_name = self._extract_raw_feature_name(transformed_name)

            if self._should_skip_feature(
                raw_feature_name=raw_feature_name,
                transformed_name=transformed_name,
                transformed_value=transformed_value,
                seen_feature_keys=seen_feature_keys,
            ):
                continue

            seen_feature_keys.add(raw_feature_name)
            raw_value = payload.get(raw_feature_name)

            ranked_features.append(
                _RankedFeature(
                    feature_key=raw_feature_name,
                    feature_label=self._humanize_feature_name(raw_feature_name),
                    impact=round(float(shap_row[idx]), 6),
                    value=self._format_feature_value(raw_value),
                )
            )

            if len(ranked_features) >= top_n:
                break

        return _TaskSummaryDraft(
            model_name=task.model_name,
            model_label=task.model_name.replace("_", " ").title(),
            ranked_features=ranked_features,
        )

    def _finalize_summary(
        self,
        draft: _TaskSummaryDraft,
        title: str,
        summary: str,
        selected_features: list[_RankedFeature],
    ) -> TaskExplanationSummary:
        key_drivers = [
            ExplanationDriver(
                label=item.feature_label,
                effect=self._build_effect(item.impact),
                reason=self._build_reason_phrase(item),
                value=item.value,
            )
            for item in selected_features
        ]

        return TaskExplanationSummary(
            model_name=draft.model_name,
            model_label=draft.model_label,
            title=title,
            summary=summary,
            key_drivers=key_drivers,
        )

    def _select_shap_row(
        self,
        task: _TaskExplainer,
        shap_values: Any,
        predicted_class_label: str | None = None,
    ) -> np.ndarray:
        class_index = self._resolve_class_index(task, predicted_class_label)

        if isinstance(shap_values, list):
            if class_index >= len(shap_values):
                class_index = 0
            return np.asarray(shap_values[class_index][0], dtype=float)

        values = np.asarray(shap_values, dtype=float)

        if values.ndim == 2:
            return np.asarray(values[0], dtype=float)

        if values.ndim == 3:
            class_count = len(task.class_labels or [])

            if class_count and values.shape[2] == class_count:
                return np.asarray(values[0, :, class_index], dtype=float)

            if class_count and values.shape[0] == class_count:
                return np.asarray(values[class_index, 0, :], dtype=float)

            if class_count and values.shape[1] == class_count:
                return np.asarray(values[0, class_index, :], dtype=float)

        raise TypeError(f"Unsupported SHAP output shape for {task.model_name}: {values.shape}")

    @staticmethod
    def _resolve_class_index(task: _TaskExplainer, predicted_class_label: str | None) -> int:
        if not task.class_labels or predicted_class_label is None:
            return 0

        try:
            return task.class_labels.index(str(predicted_class_label))
        except ValueError:
            return 0

    @staticmethod
    def _should_skip_feature(
        raw_feature_name: str,
        transformed_name: str,
        transformed_value: float,
        seen_feature_keys: set[str],
    ) -> bool:
        if raw_feature_name in seen_feature_keys:
            return True

        if raw_feature_name in HIDDEN_FEATURE_KEYS:
            return True

        if transformed_name.startswith("categorical__") and transformed_value < 0.5:
            return True

        return False

    @staticmethod
    def _extract_raw_feature_name(transformed_name: str) -> str:
        if transformed_name.startswith("numeric__"):
            return transformed_name.replace("numeric__", "", 1)

        if transformed_name.startswith("categorical__"):
            name = transformed_name.replace("categorical__", "", 1)

            for prefix in CATEGORICAL_PREFIXES:
                if name.startswith(prefix):
                    return prefix[:-1]

            return name

        return transformed_name

    @staticmethod
    def _humanize_feature_name(raw_feature_name: str) -> str:
        return FEATURE_LABELS.get(raw_feature_name, raw_feature_name.replace("_", " ").title())

    @staticmethod
    def _format_feature_value(raw_value: Any) -> float | str | None:
        if raw_value is None:
            return None

        if isinstance(raw_value, float):
            return round(raw_value, 3)

        return raw_value

    @staticmethod
    def _build_effect(impact: float) -> str:
        if impact > 0:
            return "higher"
        if impact < 0:
            return "lower"
        return "neutral"

    def _build_reason_phrase(self, feature: _RankedFeature) -> str:
        key = feature.feature_key
        value = feature.value

        if key == "traffic_level" and isinstance(value, str):
            return f"{value.replace('_', ' ')} traffic"

        if key == "weather_condition" and isinstance(value, str):
            return f"{value.replace('_', ' ')} weather"

        if key == "stop_type" and isinstance(value, str):
            return f"this {value.replace('_', ' ')} stop"

        if key == "time_bucket" and isinstance(value, str):
            return "the current time of day"

        if key == "is_rush_hour":
            return "rush-hour conditions" if self._is_truthy(value) else "off-peak conditions"

        if key == "is_terminal":
            return "terminal stop activity" if self._is_truthy(value) else "this stop not being a terminal"

        if key == "stop_sequence":
            return "where this stop sits on the route"

        if key == "trip_progress":
            return "how far along the route the bus is"

        if key == "speed_factor":
            return "current traffic flow"

        if key == "departure_delay_min":
            return "the current starting delay"

        if key == "minutes_to_next_bus":
            return "the gap to the next bus"

        if key == "headway_pressure":
            return "spacing between buses"

        if key == "weather_severity":
            return "current weather conditions"

        if key == "avg_occupancy_pct":
            return "current onboard load"

        if key == "day_of_week":
            return "the usual weekday pattern"

        if key == "transit_delay_risk":
            return "overall route conditions"

        return feature.feature_label.lower()

    @staticmethod
    def _is_truthy(value: float | str | None) -> bool:
        return str(value).strip().lower() in {"1", "1.0", "true", "yes"}

    @staticmethod
    def _humanize_crowding_level(value: str) -> str:
        return str(value).replace("_", " ").lower()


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
            ARRIVAL_MODEL_ENV_KEY,
            root / ARTIFACTS_DIRNAME / TRAINED_MODELS_DIRNAME / ARRIVAL_MODEL_FILENAME,
        ),
        crowd_model_path=_resolve_path(
            CROWD_MODEL_ENV_KEY,
            root / ARTIFACTS_DIRNAME / TRAINED_MODELS_DIRNAME / CROWD_MODEL_FILENAME,
        ),
        crowding_model_path=_resolve_path(
            CROWDING_MODEL_ENV_KEY,
            root / ARTIFACTS_DIRNAME / TRAINED_MODELS_DIRNAME / CROWDING_MODEL_FILENAME,
        ),
    )
    return ExplanationService(config=config)