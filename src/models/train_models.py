from __future__ import annotations
from pathlib import Path
from config import ModelTaskConfig, ProjectPaths, TrainingConfig
from pipeline import MultiTargetTrainingRunner
from utils import LoggerManager

COMMON_EXCLUDED_COLUMNS = [
    "observation_id",
    "trip_id",
    "date",
    "planned_arrival",
]

def build_project_paths(project_root: Path | None = None) -> ProjectPaths:
    """Create and return project path definitions.

    Parameters
    ----------
    project_root : Path | None, default=None
        Base project directory. If None, the parent of the current models folder is used.

    Returns
    -------
    ProjectPaths
        Configured project path object.
    """
    resolved_project_root = project_root or Path(__file__).resolve().parents[2]
    artifacts_dir = resolved_project_root / "artifacts"

    return ProjectPaths(
        project_root=resolved_project_root,
        processed_data_path=resolved_project_root / "data" / "raw" / "master_preprocessed.csv",
        artifacts_dir=artifacts_dir,
        trained_models_dir = artifacts_dir / "trained_models",
        predictions_dir= artifacts_dir / "predictions",
    )


def build_task_configs() -> list[ModelTaskConfig]:
    """Create the two target-specific model task definitions.

    Returns
    -------
    list[ModelTaskConfig]
        Model task configurations for delay and crowd prediction.
    """
    return [
        ModelTaskConfig(
            task_name="arrival_delay_model",
            model_name="xgboost_arrival_delay_regressor",
            target_column="delay_min",
            scoring="neg_mean_absolute_error",
            excluded_columns=COMMON_EXCLUDED_COLUMNS + ["passengers_waiting"],
        ),
        ModelTaskConfig(
            task_name="crowd_estimation_model",
            model_name="xgboost_crowd_estimation_regressor",
            target_column="passengers_waiting",
            scoring="neg_root_mean_squared_error",
            excluded_columns=COMMON_EXCLUDED_COLUMNS + ["delay_min"],
        ),
    ]


def main() -> None:
    """Run the complete multi-model training workflow."""
    logger = LoggerManager().get_logger()

    training_config = TrainingConfig(
        test_size=0.15,
        random_state=2026,
        n_iter=100,
        cv=5,
        n_jobs=1,
        split_method="chronological",
        sort_column="planned_arrival",
    )

    paths = build_project_paths()
    task_configs = build_task_configs()

    runner = MultiTargetTrainingRunner(
        paths=paths,
        training_config=training_config,
        task_configs=task_configs,
        logger=logger,
    )
    summary = runner.run()

    logger.info("Training completed for all tasks.")
    logger.info("Combined summary saved at: %s", summary["summary_path"])


if __name__ == "__main__":
    main()
