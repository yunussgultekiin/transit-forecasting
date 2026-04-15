from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from config import ModelTaskConfig, ProjectPaths, TrainingConfig
from utils import save_json, to_serializable


class BaseComponent:
    """Base class that gives access to the shared project logger."""

    def __init__(self, logger) -> None:
        self.logger = logger


class DataLoader(BaseComponent):
    """Load and validate the preprocessed master dataset."""

    def __init__(self, data_path: Path, logger) -> None:
        super().__init__(logger)
        self.data_path = data_path

    def load_csv(self) -> pd.DataFrame:
        """Load the prepared dataset from CSV."""
        self.logger.info("Loading processed dataset from: %s", self.data_path)

        if not self.data_path.exists():
            raise FileNotFoundError(f"Processed data file was not found: {self.data_path}")

        data = pd.read_csv(self.data_path)

        if data.empty:
            raise ValueError("Loaded dataset is empty.")

        self.logger.info("Dataset loaded successfully. Shape: %s", data.shape)
        return data


class DatasetValidator(BaseComponent):
    """Validate target columns and prepare clean feature sets."""

    def validate_target_column(self, data: pd.DataFrame, target_column: str) -> None:
        """Ensure that the target column exists in the dataset."""
        if target_column not in data.columns:
            raise ValueError(f"Target column '{target_column}' was not found in the dataset.")

    def build_feature_frame(
        self,
        data: pd.DataFrame,
        target_column: str,
        excluded_columns: Optional[list[str]] = None,
    ) -> tuple[pd.DataFrame, pd.Series, list[str]]:
        """Create the feature matrix and target vector."""
        excluded = set(excluded_columns or [])
        excluded.add(target_column)

        feature_columns = [column for column in data.columns if column not in excluded]
        if not feature_columns:
            raise ValueError("No usable feature columns remain after exclusions.")

        features = data[feature_columns].copy()
        target = data[target_column].copy()

        if target.isna().any():
            raise ValueError(f"Target column '{target_column}' contains missing values.")

        self.logger.info(
            "Prepared feature matrix for target=%s with %d columns.",
            target_column,
            len(feature_columns),
        )
        return features, target, feature_columns

    def summarize_dataset(
        self,
        data: pd.DataFrame,
        target_column: str,
    ) -> dict[str, Any]:
        """Build a dataset summary for reporting."""
        numeric_target = pd.to_numeric(data[target_column], errors="coerce")
        return {
            "row_count": int(len(data)),
            "column_count": int(data.shape[1]),
            "duplicate_row_count": int(data.duplicated().sum()),
            "target_min": float(numeric_target.min()),
            "target_mean": float(numeric_target.mean()),
            "target_max": float(numeric_target.max()),
        }


class TabularPreprocessorBuilder(BaseComponent):
    """Build a preprocessing pipeline for mixed numeric and categorical features."""

    def build(
        self,
        features: pd.DataFrame,
    ) -> tuple[ColumnTransformer, list[str], list[str]]:
        """Create a column transformer for numeric and categorical inputs."""
        numeric_columns = features.select_dtypes(include=[np.number, "bool"]).columns.tolist()
        categorical_columns = [column for column in features.columns if column not in numeric_columns]

        self.logger.info(
            "Preprocessing plan created. Numeric columns=%d | Categorical columns=%d",
            len(numeric_columns),
            len(categorical_columns),
        )

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", self._build_one_hot_encoder()),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", numeric_pipeline, numeric_columns),
                ("categorical", categorical_pipeline, categorical_columns),
            ],
            remainder="drop",
        )

        return preprocessor, numeric_columns, categorical_columns

    def _build_one_hot_encoder(self) -> OneHotEncoder:
        """Create a version-compatible one-hot encoder."""
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)


class DataSplitter(BaseComponent):
    """Split data into train and test partitions."""

    def __init__(self, training_config: TrainingConfig, logger) -> None:
        super().__init__(logger)
        self.training_config = training_config

    def split(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        sort_values: Optional[pd.Series] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split features and target based on the configured strategy."""
        split_method = self.training_config.split_method
        test_size = self.training_config.test_size
        random_state = self.training_config.random_state

        self.logger.info("Splitting data using method=%s", split_method)

        if split_method == "random":
            return train_test_split(
                features,
                target,
                test_size=test_size,
                random_state=random_state,
            )

        if split_method != "chronological":
            raise ValueError("Unsupported split_method. Use 'random' or 'chronological'.")

        if sort_values is None:
            raise ValueError("sort_values must be provided for chronological splitting.")

        ordering = self._build_chronological_index(sort_values=sort_values)
        ordered_features = features.loc[ordering].reset_index(drop=True)
        ordered_target = target.loc[ordering].reset_index(drop=True)

        split_index = int(len(ordered_features) * (1 - test_size))
        train_features = ordered_features.iloc[:split_index].copy()
        test_features = ordered_features.iloc[split_index:].copy()
        train_target = ordered_target.iloc[:split_index].copy()
        test_target = ordered_target.iloc[split_index:].copy()

        self.logger.info("Train shape: %s | Test shape: %s", train_features.shape, test_features.shape)
        return train_features, test_features, train_target, test_target

    def _build_chronological_index(self, sort_values: pd.Series) -> pd.Index:
        """Create an index ordered by parsed datetime values."""
        parsed_values = pd.to_datetime(sort_values, errors="coerce")
        if parsed_values.isna().all():
            raise ValueError("Chronological split failed because the sort column could not be parsed as datetime.")

        valid_mask = parsed_values.notna()
        if not valid_mask.all():
            missing_count = int((~valid_mask).sum())
            raise ValueError(f"Chronological split failed because {missing_count} sort values could not be parsed.")

        return parsed_values.sort_values(kind="stable").index


class XGBoostRegressorParameterSpace:
    """Provide the default hyperparameter search space for XGBoost regression."""

    def get_search_space(self) -> dict[str, list[Any]]:
        """Return parameter distributions for RandomizedSearchCV."""
        return {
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


class XGBoostRegressorTrainer(BaseComponent):
    """Train an XGBoost regressor inside a preprocessing pipeline."""

    def __init__(self, training_config: TrainingConfig, logger) -> None:
        super().__init__(logger)
        self.training_config = training_config

    def build_model(self, task_config: ModelTaskConfig) -> xgb.XGBRegressor:
        """Create the base XGBoost regressor."""
        return xgb.XGBRegressor(
            objective=task_config.objective,
            eval_metric=task_config.eval_metric,
            random_state=self.training_config.random_state,
            n_jobs=self.training_config.n_jobs,
            tree_method="hist",
            validate_parameters=True,
            verbosity=0,
        )

    def build_training_pipeline(
        self,
        preprocessor: ColumnTransformer,
        task_config: ModelTaskConfig,
    ) -> Pipeline:
        """Create the full training pipeline."""
        model = self.build_model(task_config=task_config)

        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

    def train(
        self,
        pipeline: Pipeline,
        task_config: ModelTaskConfig,
        train_features: pd.DataFrame,
        train_target: pd.Series,
        param_distributions: dict[str, list[Any]],
    ) -> RandomizedSearchCV:
        """Run hyperparameter search for the provided training task."""
        cv_strategy = self._build_cv_strategy()

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_distributions,
            n_iter=self.training_config.n_iter,
            scoring=task_config.scoring,
            cv=cv_strategy,
            verbose=1,
            random_state=self.training_config.random_state,
            n_jobs=self.training_config.n_jobs,
            refit=True,
        )

        self.logger.info("Starting RandomizedSearchCV for task=%s", task_config.task_name)
        search.fit(train_features, train_target)
        self.logger.info("Training completed for task=%s", task_config.task_name)
        self.logger.info("Best CV score: %.6f", float(search.best_score_))
        self.logger.info("Best parameters: %s", search.best_params_)
        return search

    def _build_cv_strategy(self) -> KFold | TimeSeriesSplit:
        """Create a CV strategy compatible with the selected split method."""
        if self.training_config.split_method == "chronological":
            return TimeSeriesSplit(
                n_splits=self.training_config.cv,
                gap=self.training_config.time_series_gap,
            )

        return KFold(
            n_splits=self.training_config.cv,
            shuffle=True,
            random_state=self.training_config.random_state,
        )


class RegressionEvaluator(BaseComponent):
    """Evaluate trained regression models and prepare reporting outputs."""

    def evaluate(
        self,
        model: Pipeline,
        test_features: pd.DataFrame,
        test_target: pd.Series,
    ) -> dict[str, Any]:
        """Calculate regression metrics and return predictions."""
        predictions = np.asarray(model.predict(test_features), dtype=float)

        metrics = {
            "mae": float(mean_absolute_error(test_target, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(test_target, predictions))),
            "r2": float(r2_score(test_target, predictions)),
        }

        residuals = test_target.to_numpy(dtype=float) - predictions
        residual_summary = {
            "residual_mean": float(np.mean(residuals)),
            "residual_std": float(np.std(residuals)),
            "residual_min": float(np.min(residuals)),
            "residual_max": float(np.max(residuals)),
        }

        self.logger.info("Evaluation metrics: %s", metrics)

        return {
            "metrics": metrics,
            "predictions": predictions,
            "residual_summary": residual_summary,
        }


class ArtifactManager(BaseComponent):
    """Save trained models, metadata, JSON results, and prediction outputs."""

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
    ) -> dict[str, Path]:
        """Persist all artifacts for a training task."""
        model_path = self.paths.get_model_output_path(task_config.task_name)
        results_path = self.paths.get_results_output_path(task_config.task_name)
        predictions_path = self.paths.get_predictions_output_path(task_config.task_name)

        joblib.dump(model, model_path)
        save_json(report, results_path)
        self._save_predictions_csv(
            output_path=predictions_path,
            features=test_features,
            target=test_target,
            predictions=predictions,
            target_name=task_config.target_column,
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
        """Save the combined training summary for all model tasks."""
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
    ) -> None:
        """Save feature values, actual targets, and predictions to CSV."""
        output_frame = features.reset_index(drop=True).copy()
        output_frame[f"actual_{target_name}"] = target.reset_index(drop=True)
        output_frame[f"predicted_{target_name}"] = pd.Series(predictions)
        output_frame.to_csv(output_path, index=False)


class TransitRegressionPipeline(BaseComponent):
    """Train and evaluate a single regression model for one target column."""

    def __init__(
        self,
        paths: ProjectPaths,
        training_config: TrainingConfig,
        task_config: ModelTaskConfig,
        logger,
    ) -> None:
        super().__init__(logger)
        self.paths = paths
        self.training_config = training_config
        self.task_config = task_config

        self.validator = DatasetValidator(logger=self.logger)
        self.preprocessor_builder = TabularPreprocessorBuilder(logger=self.logger)
        self.data_splitter = DataSplitter(training_config=self.training_config, logger=self.logger)
        self.parameter_space = XGBoostRegressorParameterSpace()
        self.trainer = XGBoostRegressorTrainer(training_config=self.training_config, logger=self.logger)
        self.evaluator = RegressionEvaluator(logger=self.logger)
        self.artifact_manager = ArtifactManager(paths=self.paths, logger=self.logger)

    def run(self, data: pd.DataFrame) -> dict[str, Any]:
        """Execute the full workflow for one model task."""
        self.logger.info("Running pipeline for task=%s", self.task_config.task_name)
        self.validator.validate_target_column(data=data, target_column=self.task_config.target_column)

        dataset_summary = self.validator.summarize_dataset(
            data=data,
            target_column=self.task_config.target_column,
        )

        features, target, raw_feature_columns = self.validator.build_feature_frame(
            data=data,
            target_column=self.task_config.target_column,
            excluded_columns=self.task_config.excluded_columns,
        )

        preprocessor, numeric_columns, categorical_columns = self.preprocessor_builder.build(features=features)

        sort_values = data[self.training_config.sort_column] if self.training_config.sort_column in data.columns else None
        train_features, test_features, train_target, test_target = self.data_splitter.split(
            features=features,
            target=target,
            sort_values=sort_values,
        )

        training_pipeline = self.trainer.build_training_pipeline(
            preprocessor=preprocessor,
            task_config=self.task_config,
        )

        param_distributions = self.task_config.custom_param_distributions or self.parameter_space.get_search_space()

        search = self.trainer.train(
            pipeline=training_pipeline,
            task_config=self.task_config,
            train_features=train_features,
            train_target=train_target,
            param_distributions=param_distributions,
        )

        best_pipeline = search.best_estimator_
        evaluation = self.evaluator.evaluate(
            model=best_pipeline,
            test_features=test_features,
            test_target=test_target,
        )

        transformed_feature_names = self._get_transformed_feature_names(best_pipeline=best_pipeline)

        report = {
            "task_info": {
                "task_name": self.task_config.task_name,
                "model_name": self.task_config.model_name,
                "target_column": self.task_config.target_column,
            },
            "dataset_summary": dataset_summary,
            "feature_summary": {
                "raw_feature_count": len(raw_feature_columns),
                "raw_feature_columns": raw_feature_columns,
                "numeric_columns": numeric_columns,
                "categorical_columns": categorical_columns,
                "transformed_feature_count": len(transformed_feature_names),
                "transformed_feature_names": transformed_feature_names,
            },
            "training_summary": {
                "training_config": asdict(self.training_config),
                "task_config": {
                    "scoring": self.task_config.scoring,
                    "objective": self.task_config.objective,
                    "eval_metric": self.task_config.eval_metric,
                    "excluded_columns": self.task_config.excluded_columns,
                },
                "train_shape": [int(train_features.shape[0]), int(train_features.shape[1])],
                "test_shape": [int(test_features.shape[0]), int(test_features.shape[1])],
                "best_cv_score": float(search.best_score_),
                "best_params": dict(search.best_params_),
            },
            "evaluation": {
                "metrics": evaluation["metrics"],
                "residual_summary": evaluation["residual_summary"],
            },
            "shap_ready": {
                "pipeline_step_names": list(best_pipeline.named_steps.keys()),
                "note": (
                    "Use pipeline.named_steps['preprocessor'] to transform input data and "
                    "pipeline.named_steps['model'] with shap.TreeExplainer for feature importance."
                ),
            },
        }

        saved_paths = self.artifact_manager.save_task_outputs(
            task_config=self.task_config,
            model=best_pipeline,
            report=report,
            test_features=test_features,
            test_target=test_target,
            predictions=evaluation["predictions"],
        )

        report["artifacts"] = {key: str(path) for key, path in saved_paths.items()}
        return to_serializable(report)

    def _get_transformed_feature_names(self, best_pipeline: Pipeline) -> list[str]:
        """Extract transformed feature names from the fitted preprocessor."""
        preprocessor = best_pipeline.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()
        return [str(name) for name in feature_names.tolist()]


class MultiTargetTrainingRunner(BaseComponent):
    """Train multiple target-specific models on the same processed dataset."""

    def __init__(
        self,
        paths: ProjectPaths,
        training_config: TrainingConfig,
        task_configs: list[ModelTaskConfig],
        logger,
    ) -> None:
        super().__init__(logger)
        self.paths = paths
        self.training_config = training_config
        self.task_configs = task_configs
        self.data_loader = DataLoader(data_path=self.paths.processed_data_path, logger=self.logger)
        self.artifact_manager = ArtifactManager(paths=self.paths, logger=self.logger)

    def run(self) -> dict[str, Any]:
        """Execute all configured training tasks."""
        self.paths.create_directories()
        data = self.data_loader.load_csv()

        all_reports: dict[str, Any] = {}
        for task_config in self.task_configs:
            pipeline = TransitRegressionPipeline(
                paths=self.paths,
                training_config=self.training_config,
                task_config=task_config,
                logger=self.logger,
            )
            task_report = pipeline.run(data=data)
            all_reports[task_config.task_name] = task_report

        summary = {
            "input_data_path": str(self.paths.processed_data_path),
            "artifacts_dir": str(self.paths.artifacts_dir),
            "trained_models_dir": str(self.paths.trained_models_dir),
            "predictions_dir": str(self.paths.predictions_dir),
            "tasks": all_reports,
        }
        summary_path = self.artifact_manager.save_overall_summary(summary=summary)
        summary["summary_path"] = str(summary_path)
        return summary