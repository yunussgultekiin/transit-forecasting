from __future__ import annotations
from models.config import (
    DEFAULT_TRAINING_CONFIG,
    TRAINING_LOGGER_NAME,
    build_default_task_configs,
    build_project_paths,
)
from models.pipeline import MultiTargetTrainingRunner
from services import get_logger

def main() -> None:
    logger = get_logger(TRAINING_LOGGER_NAME)

    training_config = DEFAULT_TRAINING_CONFIG

    paths = build_project_paths()
    task_configs = build_default_task_configs()

    runner = MultiTargetTrainingRunner(
        paths=paths,
        training_config=training_config,
        task_configs=task_configs,
        logger=logger
    )
    summary = runner.run()

    logger.info("Training completed for all tasks.")
    logger.info("Combined summary saved at: %s", summary["summary_path"])

if __name__ == "__main__":
    main()
