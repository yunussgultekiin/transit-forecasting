from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from logging_config import BACKEND_LOGGER_NAME

ARTIFACTS_DIR_NAME = "artifacts"
TRAINED_MODELS_DIR_NAME = "trained_models"
PREDICTIONS_DIR_NAME = "predictions"
MASTER_PREPROCESSED_DATA_RELATIVE_PATH = Path("data") / "raw" / "master_preprocessed.csv"
TRAINING_SUMMARY_FILE_NAME = "training_summary.json"
ARRIVAL_TASK_ID = "arrival_delay_model"
CROWD_TASK_ID = "crowd_estimation_model"
CROWDING_TASK_ID = "crowding_level_model"
ARRIVAL_MODEL_ID = "gradient_boosting_arrival_regressor"
CROWD_MODEL_ID = "xgboost_crowd_estimation_regressor"
CROWDING_MODEL_ID = "logistic_regression_crowding_level_classifier"
ARRIVAL_TARGET_FIELD = "delay_min"
CROWD_TARGET_FIELD = "passengers_waiting"
CROWDING_TARGET_FIELD = "crowding_level"
ARRIVAL_SCORE_METRIC = "r2"
CROWD_SCORE_METRIC = "neg_root_mean_squared_error"
CROWDING_SCORE_METRIC = "f1_weighted"
ARRIVAL_MODEL_PATH_ENV_VAR = "PT_ARRIVAL_MODEL_PATH"
CROWD_MODEL_PATH_ENV_VAR = "PT_CROWD_MODEL_PATH"
CROWDING_MODEL_PATH_ENV_VAR = "PT_CROWDING_MODEL_PATH"
ARRIVAL_MODEL_FILE_NAME = "arrival_delay_model.joblib"
CROWD_MODEL_FILE_NAME = "crowd_estimation_model.joblib"
CROWDING_MODEL_FILE_NAME = "crowding_level_model.joblib"

COMMON_EXCLUDED_COLUMNS = [
    "observation_id",
    "trip_id",
    "date",
    "planned_arrival",
]

ARRIVAL_EXCLUDED_COLUMNS = COMMON_EXCLUDED_COLUMNS + [
    "passengers_waiting",
    "crowding_level",
    "pf_avg_passengers_waiting",
    "pf_avg_passengers_boarding",
    "pf_avg_dwell_time_min",
    "pf_sample_count",
    "pf_std_passengers_waiting",
    "pf_max_passengers_waiting",
    "pf_crowding_level",
    "passenger_flow_match_level",
]

CROWD_EXCLUDED_COLUMNS = COMMON_EXCLUDED_COLUMNS + [
    "delay_min",
    "crowding_level",
    "pf_avg_passengers_waiting",
    "pf_avg_passengers_boarding",
    "pf_avg_dwell_time_min",
    "pf_sample_count",
    "pf_std_passengers_waiting",
    "pf_max_passengers_waiting",
    "pf_crowding_level",
    "passenger_flow_match_level",
]

CROWDING_EXCLUDED_COLUMNS = COMMON_EXCLUDED_COLUMNS + [
    "delay_min",
    "passengers_waiting",
    "pf_avg_passengers_waiting",
    "pf_avg_passengers_boarding",
    "pf_avg_dwell_time_min",
    "pf_sample_count",
    "pf_std_passengers_waiting",
    "pf_max_passengers_waiting",
    "pf_crowding_level",
    "passenger_flow_match_level",
]

DEFAULT_OBJECTIVE = "reg:squarederror"
DEFAULT_EVAL_METRIC = "rmse"
SPLIT_METHOD_RANDOM = "random"
SPLIT_METHOD_CHRONOLOGICAL = "chronological"
DEFAULT_SPLIT_METHOD = SPLIT_METHOD_CHRONOLOGICAL
DEFAULT_SORT_COLUMN = "planned_arrival"
DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_STATE = 2026
DEFAULT_N_ITER = 40
DEFAULT_CV = 5
DEFAULT_N_JOBS = 1
DEFAULT_TIME_SERIES_GAP = 0

TRAINING_LOGGER_NAME = BACKEND_LOGGER_NAME
INFERENCE_LOGGER_NAME = BACKEND_LOGGER_NAME

PREDICTION_ROUND_DECIMALS = 4

SHAP_TOP_N_DEFAULT = 15
SHAP_DIRECTION_EPSILON = 1e-9
SHAP_SHAP_VALUE_DECIMALS = 6
SHAP_PREDICTION_DECIMALS = 4

LOGISTIC_REGRESSION_MAX_ITER = 1000
XGBOOST_TREE_METHOD = "hist"
XGBOOST_VALIDATE_PARAMETERS = True
XGBOOST_VERBOSITY = 0
XGBOOST_REGRESSOR_OBJECTIVE = "count:poisson"
XGBOOST_REGRESSOR_EVAL_METRIC = "rmse"

XGBOOST_REGRESSOR_PARAM_SPACE = {
    "model__n_estimators": [200, 300, 400, 500, 600],
    "model__max_depth": [3, 4, 5, 6],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.10],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5, 7, 9],
    "model__gamma": [0.0, 0.1, 0.3, 0.5],
    "model__reg_alpha": [0.0, 0.01, 0.1, 0.5, 1.0],
    "model__reg_lambda": [1.0, 1.5, 2.0, 3.0, 5.0],
}

GRADIENT_BOOSTING_REGRESSOR_PARAM_SPACE = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__max_depth": [2, 3, 4, 5],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
}

LOGISTIC_REGRESSION_CLASSIFIER_PARAM_SPACE = {
    "model__C": [0.01, 0.1, 1.0, 10.0],
    "model__max_iter": [500, 1000],
    "model__solver": ["lbfgs", "saga"],
}

XGBOOST_CLASSIFIER_PARAM_SPACE = {
    "model__n_estimators": [200, 300, 400, 500, 600],
    "model__max_depth": [3, 4, 5, 6],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.10],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5, 7, 9],
    "model__gamma": [0.0, 0.1, 0.3, 0.5],
    "model__reg_alpha": [0.0, 0.01, 0.1, 0.5, 1.0],
    "model__reg_lambda": [1.0, 1.5, 2.0, 3.0, 5.0],
}

@dataclass(slots=True)
class ProjectPaths:
    project_root: Path
    processed_data_path: Path
    artifacts_dir: Path
    trained_models_dir: Path
    predictions_dir: Path

    def create_directories(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.trained_models_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_dir.mkdir(parents=True, exist_ok=True)

    def get_model_output_path(self, task_name: str) -> Path:
        return self.trained_models_dir / f"{task_name}.joblib"

    def get_results_output_path(self, task_name: str) -> Path:
        return self.artifacts_dir / f"{task_name}_results.json"

    def get_predictions_output_path(self, task_name: str) -> Path:
        return self.predictions_dir / f"{task_name}_predictions.csv"

    def get_summary_output_path(self) -> Path:
        return self.artifacts_dir / TRAINING_SUMMARY_FILE_NAME


@dataclass(slots=True)
class TrainingConfig:
    test_size: float = DEFAULT_TEST_SIZE
    random_state: int = DEFAULT_RANDOM_STATE
    n_iter: int = DEFAULT_N_ITER
    cv: int = DEFAULT_CV
    n_jobs: int = DEFAULT_N_JOBS
    split_method: str = DEFAULT_SPLIT_METHOD
    sort_column: str = DEFAULT_SORT_COLUMN
    time_series_gap: int = DEFAULT_TIME_SERIES_GAP


@dataclass(slots=True)
class ModelTaskConfig:
    task_name: str
    model_name: str
    target_column: str
    scoring: str
    task_type: Literal["regression", "classification"] = "regression"
    objective: str = DEFAULT_OBJECTIVE
    eval_metric: str = DEFAULT_EVAL_METRIC
    excluded_columns: list[str] = field(default_factory=list)
    custom_param_distributions: dict[str, list[Any]] | None = None

def build_project_paths(project_root: Path | None = None) -> ProjectPaths:
    from runtime_config import resolve_project_root

    resolved_project_root = resolve_project_root(project_root)
    artifacts_dir = resolved_project_root / ARTIFACTS_DIR_NAME

    return ProjectPaths(
        project_root=resolved_project_root,
        processed_data_path=resolved_project_root / MASTER_PREPROCESSED_DATA_RELATIVE_PATH,
        artifacts_dir=artifacts_dir,
        trained_models_dir=artifacts_dir / TRAINED_MODELS_DIR_NAME,
        predictions_dir=artifacts_dir / PREDICTIONS_DIR_NAME,
    )

def build_default_task_configs() -> list[ModelTaskConfig]:
    return [
        ModelTaskConfig(
            task_name=ARRIVAL_TASK_ID,
            model_name=ARRIVAL_MODEL_ID,
            target_column=ARRIVAL_TARGET_FIELD,
            scoring=ARRIVAL_SCORE_METRIC,
            excluded_columns=ARRIVAL_EXCLUDED_COLUMNS,
        ),
        ModelTaskConfig(
            task_name=CROWD_TASK_ID,
            model_name=CROWD_MODEL_ID,
            target_column=CROWD_TARGET_FIELD,
            scoring=CROWD_SCORE_METRIC,
            excluded_columns=CROWD_EXCLUDED_COLUMNS,
        ),
        ModelTaskConfig(
            task_name=CROWDING_TASK_ID,
            model_name=CROWDING_MODEL_ID,
            target_column=CROWDING_TARGET_FIELD,
            scoring=CROWDING_SCORE_METRIC,
            task_type="classification",
            excluded_columns=CROWDING_EXCLUDED_COLUMNS,
            custom_param_distributions={"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
    ]

DEFAULT_TRAINING_CONFIG = TrainingConfig(
    test_size=0.15,
    random_state=DEFAULT_RANDOM_STATE,
    n_iter=25,
    cv=DEFAULT_CV,
    n_jobs=-1,
    split_method=DEFAULT_SPLIT_METHOD,
    sort_column=DEFAULT_SORT_COLUMN,
)
    