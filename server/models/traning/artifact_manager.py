from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from models.config import ModelTaskConfig, ProjectPaths
from models.utils import save_json

from .base import BaseComponent


class ArtifactManager(BaseComponent):
    def __init__(self, paths: ProjectPaths, logger) -> None:
        super().__init__(logger)
        self.paths = paths

    def save_task_outputs(
        self,
        task_config: ModelTaskConfig,
        model: Pipeline,
        report: dict[str, Any],
        test_features: pd.DataFrame,
        test_target: pd.Series,
        predictions: np.ndarray,
        label_encoder: LabelEncoder | None = None,
    ) -> dict[str, Path]:
        model_path = self.paths.get_model_output_path(task_config.task_name)
        results_path = self.paths.get_results_output_path(task_config.task_name)
        predictions_path = self.paths.get_predictions_output_path(
            task_config.task_name
        )

        joblib.dump(model, model_path)
        save_json(report, results_path)
        self._save_predictions_csv(
            output_path=predictions_path,
            features=test_features,
            target=test_target,
            predictions=predictions,
            target_name=task_config.target_column,
            label_encoder=label_encoder,
        )

        self.logger.info("Saved model artifact: %s", model_path)
        self.logger.info("Saved JSON report: %s", results_path)
        self.logger.info("Saved predictions file: %s", predictions_path)

        return {
            "model_path": model_path,
            "results_path": results_path,
            "predictions_path": predictions_path,
        }

    def save_overall_summary(self, summary: dict[str, Any]) -> Path:
        output_path = self.paths.get_summary_output_path()
        save_json(summary, output_path)
        self.logger.info("Saved combined training summary: %s", output_path)
        return output_path

    def _save_predictions_csv(
        self,
        output_path: Path,
        features: pd.DataFrame,
        target: pd.Series,
        predictions: np.ndarray,
        target_name: str,
        label_encoder: LabelEncoder | None = None,
    ) -> None:
        output_frame = features.reset_index(drop=True).copy()
        actual_values = target.reset_index(drop=True)
        predicted_values = pd.Series(predictions)

        if label_encoder is not None:
            actual_values = pd.Series(
                label_encoder.inverse_transform(actual_values.to_numpy())
            )

        output_frame[f"actual_{target_name}"] = actual_values
        output_frame[f"predicted_{target_name}"] = predicted_values
        output_frame.to_csv(output_path, index=False)