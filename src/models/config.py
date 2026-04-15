from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ProjectPaths:
    """Store input and output paths used during model training."""

    project_root: Path
    processed_data_path: Path
    artifacts_dir: Path
    trained_models_dir: Path
    predictions_dir: Path

    def create_directories(self) -> None:
        """Create all required output directories if they do not already exist."""
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.trained_models_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_dir.mkdir(parents=True, exist_ok=True)

    def get_model_output_path(self, task_name: str) -> Path:
        """Return the output path for the serialized model."""
        return self.trained_models_dir / f"{task_name}.joblib"

    def get_results_output_path(self, task_name: str) -> Path:
        """Return the output path for the task-specific JSON report."""
        return self.artifacts_dir / f"{task_name}_results.json"

    def get_predictions_output_path(self, task_name: str) -> Path:
        """Return the output path for the prediction CSV file."""
        return self.predictions_dir / f"{task_name}_predictions.csv"

    def get_summary_output_path(self) -> Path:
        """Return the output path for the combined training summary."""
        return self.artifacts_dir / "training_summary.json"


@dataclass(slots=True)
class TrainingConfig:
    """Store shared training settings."""

    test_size: float = 0.20
    random_state: int = 2026
    n_iter: int = 40
    cv: int = 5
    n_jobs: int = 1
    split_method: str = "chronological"
    sort_column: str = "planned_arrival"
    time_series_gap: int = 0


@dataclass(slots=True)
class ModelTaskConfig:
    """Define target-specific settings for one training task."""

    task_name: str
    model_name: str
    target_column: str
    scoring: str
    objective: str = "reg:squarederror"
    eval_metric: str = "rmse"
    excluded_columns: list[str] = field(default_factory=list)
    custom_param_distributions: dict[str, list[Any]] | None = None