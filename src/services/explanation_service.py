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


@dataclass(slots=True)
class ExplanationServiceConfig:
    """
    Description
    -----------
    Path configuration for explanation model artifacts.

    Parameters
    ----------
    arrival_model_path : Path
        Serialized arrival model pipeline path.
    crowd_model_path : Path
        Serialized crowd model pipeline path.

    Returns
    -------
    None
    """

    arrival_model_path: Path
    crowd_model_path: Path


@dataclass(slots=True)
class _TaskExplainer:
    model_name: str
    pipeline: Pipeline
    explainer: shap.TreeExplainer
    transformed_feature_names: list[str]


class ExplanationService:
    """
    Description
    -----------
    Generate lightweight SHAP summaries for unified prediction responses.

    Parameters
    ----------
    config : ExplanationServiceConfig
        Paths for loading trained model pipelines.

    Returns
    -------
    None
    """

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
        """
        Description
        -----------
        Return compact top-feature SHAP summaries for both models.

        Parameters
        ----------
        features : TransitPredictionFeatures
            Shared input feature vector.
        top_n : int
            Number of top transformed features to include per model.

        Returns
        -------
        list[TaskExplanationSummary]
            Arrival and crowd explanation summaries.
        """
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

        frame = pd.DataFrame([payload])[required]
        transformed = preprocessor.transform(frame)

        transformed_array = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
        shap_values = task.explainer.shap_values(transformed_array)
        shap_row = np.asarray(shap_values[0])
        transformed_row = transformed_array[0]

        sorted_indices = np.argsort(np.abs(shap_row))[::-1][:top_n]
        top_features = [
            FeatureAttribution(
                feature=task.transformed_feature_names[idx],
                impact=round(float(shap_row[idx]), 6),
                value=round(float(transformed_row[idx]), 6),
            )
            for idx in sorted_indices
        ]

        return TaskExplanationSummary(model_name=task.model_name, top_features=top_features)


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(env_key: str, fallback: Path) -> Path:
    raw = os.getenv(env_key)
    if not raw:
        return fallback
    return Path(raw).expanduser().resolve()


@lru_cache(maxsize=1)
def get_explanation_service() -> ExplanationService:
    """
    Description
    -----------
    Build a cached explanation service shared across requests.

    Parameters
    ----------
    None

    Returns
    -------
    ExplanationService
        SHAP explanation service singleton.
    """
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
