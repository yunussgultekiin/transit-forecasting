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
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, RandomizedSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from models.config import (
    GRADIENT_BOOSTING_REGRESSOR_PARAM_SPACE,
    LOGISTIC_REGRESSION_CLASSIFIER_PARAM_SPACE,
    LOGISTIC_REGRESSION_MAX_ITER,
    ModelTaskConfig,
    ProjectPaths,
    SPLIT_METHOD_CHRONOLOGICAL,
    SPLIT_METHOD_RANDOM,
    TrainingConfig,
    XGBOOST_CLASSIFIER_PARAM_SPACE,
    XGBOOST_REGRESSOR_EVAL_METRIC,
    XGBOOST_REGRESSOR_OBJECTIVE,
    XGBOOST_REGRESSOR_PARAM_SPACE,
    XGBOOST_TREE_METHOD,
    XGBOOST_VALIDATE_PARAMETERS,
    XGBOOST_VERBOSITY,
)
from models.utils import save_json, to_serializable


class BaseComponent:
    def __init__(self, logger) -> None:
        self.logger = logger

def _build_evaluation_report(evaluation: dict[str, Any]) -> dict[str, Any]:
    excluded_keys = {"predictions", "encoded_predictions"}
    return {key: value for key, value in evaluation.items() if key not in excluded_keys}

class DataLoader(BaseComponent):
    def __init__(self, data_path: Path, logger) -> None:
        super().__init__(logger)
        self.data_path = data_path

    def load_csv(self) -> pd.DataFrame:
        self.logger.info("Loading processed dataset from: %s", self.data_path)

        if not self.data_path.exists():
            raise FileNotFoundError(f"Processed data file was not found: {self.data_path}")

        data = pd.read_csv(self.data_path)

        if data.empty:
            raise ValueError("Loaded dataset is empty.")

        self.logger.info("Dataset loaded successfully. Shape: %s", data.shape)
        return data

class DatasetValidator(BaseComponent):
    def validate_target_column(self, data: pd.DataFrame, target_column: str) -> None:
        if target_column not in data.columns:
            raise ValueError(f"Target column '{target_column}' was not found in the dataset.")

    def build_feature_frame(
        self,
        data: pd.DataFrame,
        target_column: str,
        excluded_columns: Optional[list[str]] = None
    ) -> tuple[pd.DataFrame, pd.Series, list[str]]:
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
            len(feature_columns)
        )
        return features, target, feature_columns

    def summarize_dataset(
        self,
        data: pd.DataFrame,
        target_column: str,
        task_type: str = "regression"
    ) -> dict[str, Any]:
        summary = {
            "row_count": int(len(data)),
            "column_count": int(data.shape[1]),
            "duplicate_row_count": int(data.duplicated().sum()),
        }

        if task_type == "classification":
            distribution = (
                data[target_column]
                .astype(str)
                .value_counts(dropna=False)
                .to_dict()
            )
            summary["class_distribution"] = {
                str(label): int(count) for label, count in distribution.items()
            }
            return summary

        numeric_target = pd.to_numeric(data[target_column], errors="coerce")
        summary.update(
            {
                "target_min": float(numeric_target.min()),
                "target_mean": float(numeric_target.mean()),
                "target_max": float(numeric_target.max())
            }
        )
        return summary

class TabularPreprocessorBuilder(BaseComponent):
    def build(self,features: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
        numeric_columns = features.select_dtypes(include=[np.number, "bool"]).columns.tolist()
        categorical_columns = [column for column in features.columns if column not in numeric_columns]

        self.logger.info(
            "Preprocessing plan created. Numeric columns=%d | Categorical columns=%d",
            len(numeric_columns),
            len(categorical_columns)
        )

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median"))
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", self._build_one_hot_encoder())
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", numeric_pipeline, numeric_columns),
                ("categorical", categorical_pipeline, categorical_columns)
            ],
            remainder="drop"
        )

        return preprocessor, numeric_columns, categorical_columns

    def _build_one_hot_encoder(self) -> OneHotEncoder:
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)

class DataSplitter(BaseComponent):
    def __init__(self, training_config: TrainingConfig, logger) -> None:
        super().__init__(logger)
        self.training_config = training_config

    def split(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        sort_values: Optional[pd.Series] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        split_method = self.training_config.split_method
        test_size = self.training_config.test_size
        random_state = self.training_config.random_state

        self.logger.info("Splitting data using method=%s", split_method)

        if split_method == SPLIT_METHOD_RANDOM:
            return train_test_split(
                features,
                target,
                test_size=test_size,
                random_state=random_state
            )

        if split_method != SPLIT_METHOD_CHRONOLOGICAL:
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
        parsed_values = pd.to_datetime(sort_values, errors="coerce")
        if parsed_values.isna().all():
            raise ValueError("Chronological split failed because the sort column could not be parsed as datetime.")

        valid_mask = parsed_values.notna()
        if not valid_mask.all():
            missing_count = int((~valid_mask).sum())
            raise ValueError(f"Chronological split failed because {missing_count} sort values could not be parsed.")

        return parsed_values.sort_values(kind="stable").index

class XGBoostRegressorParameterSpace:
    def get_search_space(self) -> dict[str, list[Any]]:
        return dict(XGBOOST_REGRESSOR_PARAM_SPACE)

class GradientBoostingRegressorParameterSpace:
    def get_search_space(self) -> dict[str, list[Any]]:
        return dict(GRADIENT_BOOSTING_REGRESSOR_PARAM_SPACE)

class LogisticRegressionClassifierParameterSpace:
    def get_search_space(self) -> dict[str, list[Any]]:
        return dict(LOGISTIC_REGRESSION_CLASSIFIER_PARAM_SPACE)


class LogisticRegressionClassifierTrainer(BaseComponent):
    def __init__(self, training_config: TrainingConfig, logger) -> None:
        super().__init__(logger)
        self.training_config = training_config

    def build_model(self) -> LogisticRegression:
        return LogisticRegression(
            random_state=self.training_config.random_state,
            max_iter=LOGISTIC_REGRESSION_MAX_ITER,
        )

    def build_training_pipeline(
        self,
        preprocessor: ColumnTransformer,
        task_config: ModelTaskConfig
    ) -> Pipeline:
        model = self.build_model()
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("scaler", StandardScaler()),
                ("model", model)
            ]
        )

    def train(
        self,
        pipeline: Pipeline,
        task_config: ModelTaskConfig,
        train_features: pd.DataFrame,
        train_target: np.ndarray,
        param_distributions: dict[str, list[Any]]
    ) -> RandomizedSearchCV:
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
            refit=True
        )

        self.logger.info("Starting RandomizedSearchCV for task=%s", task_config.task_name)
        search.fit(train_features, train_target)
        self.logger.info("Training completed for task=%s", task_config.task_name)
        self.logger.info("Best CV score: %.6f", float(search.best_score_))
        self.logger.info("Best parameters: %s", search.best_params_)
        return search

    def _build_cv_strategy(self) -> KFold | TimeSeriesSplit:
        if self.training_config.split_method == SPLIT_METHOD_CHRONOLOGICAL:
            return TimeSeriesSplit(
                n_splits=self.training_config.cv,
                gap=self.training_config.time_series_gap
            )
        return KFold(
            n_splits=self.training_config.cv,
            shuffle=True,
            random_state=self.training_config.random_state
        )


class XGBoostClassifierParameterSpace:
    def get_search_space(self) -> dict[str, list[Any]]:
        return dict(XGBOOST_CLASSIFIER_PARAM_SPACE)

class XGBoostRegressorTrainer(BaseComponent):
    def __init__(self, training_config: TrainingConfig, logger) -> None:
        super().__init__(logger)
        self.training_config = training_config

    def build_model(self, task_config: ModelTaskConfig) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(
            objective=XGBOOST_REGRESSOR_OBJECTIVE,
            eval_metric=XGBOOST_REGRESSOR_EVAL_METRIC,
            random_state=self.training_config.random_state,
            n_jobs=self.training_config.n_jobs,
            tree_method=XGBOOST_TREE_METHOD,
            validate_parameters=XGBOOST_VALIDATE_PARAMETERS,
            verbosity=XGBOOST_VERBOSITY
        )

    def build_training_pipeline(
            self,
            preprocessor: ColumnTransformer,
            task_config: ModelTaskConfig
            ) -> Pipeline:
        model = self.build_model(task_config=task_config)
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

    def train(
        self,
        pipeline: Pipeline,
        task_config: ModelTaskConfig,
        train_features: pd.DataFrame,
        train_target: pd.Series,
        param_distributions: dict[str, list[Any]]
    ) -> RandomizedSearchCV:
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
            refit=True
        )

        self.logger.info("Starting RandomizedSearchCV for task=%s", task_config.task_name)
        search.fit(train_features, train_target)
        self.logger.info("Training completed for task=%s", task_config.task_name)
        self.logger.info("Best CV score: %.6f", float(search.best_score_))
        self.logger.info("Best parameters: %s", search.best_params_)
        return search

    def _build_cv_strategy(self) -> KFold | TimeSeriesSplit:
        if self.training_config.split_method == SPLIT_METHOD_CHRONOLOGICAL:
            return TimeSeriesSplit(
                n_splits=self.training_config.cv,
                gap=self.training_config.time_series_gap
            )

        return KFold(
            n_splits=self.training_config.cv,
            shuffle=True,
            random_state=self.training_config.random_state
        )

class GradientBoostingRegressorTrainer(BaseComponent):
    def __init__(self, training_config: TrainingConfig, logger) -> None:
        super().__init__(logger)
        self.training_config = training_config

    def build_model(self, task_config: ModelTaskConfig) -> GradientBoostingRegressor:
        return GradientBoostingRegressor(
            random_state=self.training_config.random_state
        )

    def build_training_pipeline(
        self,
        preprocessor: ColumnTransformer,
        task_config: ModelTaskConfig
    ) -> Pipeline:
        model = self.build_model(task_config=task_config)
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

    def train(
        self,
        pipeline: Pipeline,
        task_config: ModelTaskConfig,
        train_features: pd.DataFrame,
        train_target: pd.Series,
        param_distributions: dict[str, list[Any]]
    ) -> RandomizedSearchCV:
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
            refit=True
        )

        self.logger.info("Starting RandomizedSearchCV for task=%s", task_config.task_name)
        search.fit(train_features, train_target)
        self.logger.info("Training completed for task=%s", task_config.task_name)
        self.logger.info("Best CV score: %.6f", float(search.best_score_))
        self.logger.info("Best parameters: %s", search.best_params_)
        return search

    def _build_cv_strategy(self) -> KFold | TimeSeriesSplit:
        if self.training_config.split_method == SPLIT_METHOD_CHRONOLOGICAL:
            return TimeSeriesSplit(
                n_splits=self.training_config.cv,
                gap=self.training_config.time_series_gap
            )

        return KFold(
            n_splits=self.training_config.cv,
            shuffle=True,
            random_state=self.training_config.random_state
        )

class XGBoostClassifierTrainer(BaseComponent):
    def __init__(self, training_config: TrainingConfig, logger) -> None:
        super().__init__(logger)
        self.training_config = training_config

    def build_model(self, task_config: ModelTaskConfig) -> xgb.XGBClassifier:
        return xgb.XGBClassifier(
            objective=task_config.objective,
            eval_metric=task_config.eval_metric,
            random_state=self.training_config.random_state,
            n_jobs=self.training_config.n_jobs,
            tree_method=XGBOOST_TREE_METHOD,
            validate_parameters=XGBOOST_VALIDATE_PARAMETERS,
            verbosity=XGBOOST_VERBOSITY
        )

    def build_training_pipeline(
        self,
        preprocessor: ColumnTransformer,
        task_config: ModelTaskConfig
    ) -> Pipeline:
        model = self.build_model(task_config=task_config)
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

    def train(
        self,
        pipeline: Pipeline,
        task_config: ModelTaskConfig,
        train_features: pd.DataFrame,
        train_target: np.ndarray,
        param_distributions: dict[str, list[Any]]
    ) -> RandomizedSearchCV:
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
            refit=True
        )

        self.logger.info("Starting RandomizedSearchCV for task=%s", task_config.task_name)
        search.fit(train_features, train_target)
        self.logger.info("Training completed for task=%s", task_config.task_name)
        self.logger.info("Best CV score: %.6f", float(search.best_score_))
        self.logger.info("Best parameters: %s", search.best_params_)
        return search

    def _build_cv_strategy(self) -> KFold | TimeSeriesSplit:
        if self.training_config.split_method == "chronological":
            return TimeSeriesSplit(
                n_splits=self.training_config.cv,
                gap=self.training_config.time_series_gap
            )

        return KFold(
            n_splits=self.training_config.cv,
            shuffle=True,
            random_state=self.training_config.random_state
        )

class RegressionEvaluator(BaseComponent):
    def evaluate(
        self,
        model: Pipeline,
        test_features: pd.DataFrame,
        test_target: pd.Series
    ) -> dict[str, Any]:
        predictions = np.asarray(model.predict(test_features), dtype=float)

        metrics = {
            "mae": float(mean_absolute_error(test_target, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(test_target, predictions))),
            "r2": float(r2_score(test_target, predictions))
        }

        residuals = test_target.to_numpy(dtype=float) - predictions
        residual_summary = {
            "residual_mean": float(np.mean(residuals)),
            "residual_std": float(np.std(residuals)),
            "residual_min": float(np.min(residuals)),
            "residual_max": float(np.max(residuals))
        }

        self.logger.info("Evaluation metrics: %s", metrics)

        return {
            "metrics": metrics,
            "predictions": predictions,
            "residual_summary": residual_summary
        }

class ClassificationEvaluator(BaseComponent):
    def evaluate(
        self,
        model: Pipeline,
        train_features: pd.DataFrame,
        train_target: np.ndarray,
        test_features: pd.DataFrame,
        test_target: np.ndarray,
        label_encoder: LabelEncoder
    ) -> dict[str, Any]:
        train_predictions = np.asarray(model.predict(train_features))
        test_predictions = np.asarray(model.predict(test_features))

        train_accuracy = float(accuracy_score(train_target, train_predictions))
        test_accuracy = float(accuracy_score(test_target, test_predictions))
        train_weighted_f1 = float(f1_score(train_target, train_predictions, average="weighted"))
        test_weighted_f1 = float(f1_score(test_target, test_predictions, average="weighted"))
        test_macro_f1 = float(f1_score(test_target, test_predictions, average="macro"))
        f1_gap = float(train_weighted_f1 - test_weighted_f1)

        test_roc_auc_ovr: float | None = None
        if hasattr(model, "predict_proba"):
            try:
                test_proba = model.predict_proba(test_features)
                test_roc_auc_ovr = float(
                    roc_auc_score(test_target, test_proba, multi_class="ovr", average="macro")
                )
            except ValueError:
                test_roc_auc_ovr = None

        decoded_predictions = label_encoder.inverse_transform(test_predictions)

        self.logger.info(
            "Classification metrics: test_accuracy=%.4f test_weighted_f1=%.4f",
            test_accuracy,
            test_weighted_f1
        )

        return {
            "metrics": {
                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "train_weighted_f1": train_weighted_f1,
                "test_weighted_f1": test_weighted_f1,
                "test_macro_f1": test_macro_f1,
                "test_roc_auc_ovr": test_roc_auc_ovr,
                "f1_gap": f1_gap
            },
            "predictions": decoded_predictions,
            "encoded_predictions": test_predictions
        }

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
        label_encoder: LabelEncoder | None = None
    ) -> dict[str, Path]:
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
            label_encoder=label_encoder
        )

        self.logger.info("Saved model artifact: %s", model_path)
        self.logger.info("Saved JSON report: %s", results_path)
        self.logger.info("Saved predictions file: %s", predictions_path)

        return {
            "model_path": model_path,
            "results_path": results_path,
            "predictions_path": predictions_path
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
        label_encoder: LabelEncoder | None = None
    ) -> None:
        output_frame = features.reset_index(drop=True).copy()
        actual_values = target.reset_index(drop=True)
        predicted_values = pd.Series(predictions)

        if label_encoder is not None:
            actual_values = pd.Series(label_encoder.inverse_transform(actual_values.to_numpy()))

        output_frame[f"actual_{target_name}"] = actual_values
        output_frame[f"predicted_{target_name}"] = predicted_values
        output_frame.to_csv(output_path, index=False)

class TransitRegressionPipeline(BaseComponent):
    def __init__(self,paths: ProjectPaths,training_config: TrainingConfig,task_config: ModelTaskConfig,logger) -> None:
        super().__init__(logger)
        self.paths = paths
        self.training_config = training_config
        self.task_config = task_config
        self.validator = DatasetValidator(logger=self.logger)
        self.preprocessor_builder = TabularPreprocessorBuilder(logger=self.logger)
        self.data_splitter = DataSplitter(training_config=self.training_config, logger=self.logger)
        if "gradient_boosting" in self.task_config.model_name:
            self.parameter_space = GradientBoostingRegressorParameterSpace()
            self.trainer = GradientBoostingRegressorTrainer(training_config=self.training_config, logger=self.logger)
        else:
            self.parameter_space = XGBoostRegressorParameterSpace()
            self.trainer = XGBoostRegressorTrainer(training_config=self.training_config, logger=self.logger)
        self.evaluator = RegressionEvaluator(logger=self.logger)
        self.artifact_manager = ArtifactManager(paths=self.paths, logger=self.logger)

    def run(self, data: pd.DataFrame) -> dict[str, Any]:
        self.logger.info("Running pipeline for task=%s", self.task_config.task_name)
        self.validator.validate_target_column(data=data, target_column=self.task_config.target_column)

        dataset_summary = self.validator.summarize_dataset(
            data=data,
            target_column=self.task_config.target_column,
            task_type="regression"
        )

        features, target, raw_feature_columns = self.validator.build_feature_frame(
            data=data,
            target_column=self.task_config.target_column,
            excluded_columns=self.task_config.excluded_columns
        )

        preprocessor, numeric_columns, categorical_columns = self.preprocessor_builder.build(features=features)

        sort_values = data[self.training_config.sort_column] if self.training_config.sort_column in data.columns else None
        train_features, test_features, train_target, test_target = self.data_splitter.split(
            features=features,
            target=target,
            sort_values=sort_values
        )

        training_pipeline = self.trainer.build_training_pipeline(
            preprocessor=preprocessor,
            task_config=self.task_config
        )

        param_distributions = self.task_config.custom_param_distributions or self.parameter_space.get_search_space()

        search = self.trainer.train(
            pipeline=training_pipeline,
            task_config=self.task_config,
            train_features=train_features,
            train_target=train_target,
            param_distributions=param_distributions
        )

        best_pipeline = search.best_estimator_

        evaluation = self.evaluator.evaluate(
            model=best_pipeline,
            test_features=test_features,
            test_target=test_target
        )

        transformed_feature_names = self._get_transformed_feature_names(best_pipeline=best_pipeline)

        report = {
            "task_info": {
                "task_name": self.task_config.task_name,
                "model_name": self.task_config.model_name,
                "target_column": self.task_config.target_column
            },
            "dataset_summary": dataset_summary,
            "feature_summary": {
                "raw_feature_count": len(raw_feature_columns),
                "raw_feature_columns": raw_feature_columns,
                "numeric_columns": numeric_columns,
                "categorical_columns": categorical_columns,
                "transformed_feature_count": len(transformed_feature_names),
                "transformed_feature_names": transformed_feature_names
            },
            "training_summary": {
                "training_config": asdict(self.training_config),
                "task_config": {
                    "scoring": self.task_config.scoring,
                    "objective": self.task_config.objective,
                    "eval_metric": self.task_config.eval_metric,
                    "excluded_columns": self.task_config.excluded_columns
                },
                "train_shape": [int(train_features.shape[0]), int(train_features.shape[1])],
                "test_shape": [int(test_features.shape[0]), int(test_features.shape[1])],
                "best_cv_score": float(search.best_score_),
                "best_params": dict(search.best_params_)
            },
            "evaluation": _build_evaluation_report(evaluation),
            "shap_ready": {
                "pipeline_step_names": list(best_pipeline.named_steps.keys()),
                "note": (
                    "Use pipeline.named_steps['preprocessor'] to transform input data and "
                    "pipeline.named_steps['model'] with shap.TreeExplainer for feature importance."
                )
            }
        }

        saved_paths = self.artifact_manager.save_task_outputs(
            task_config=self.task_config,
            model=best_pipeline,
            report=report,
            test_features=test_features,
            test_target=test_target,
            predictions=evaluation["predictions"]
        )

        report["artifacts"] = {key: str(path) for key, path in saved_paths.items()}
        return to_serializable(report)

    def _get_transformed_feature_names(self, best_pipeline: Pipeline) -> list[str]:
        preprocessor = best_pipeline.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()
        return [str(name) for name in feature_names.tolist()]

class TransitClassificationPipeline(BaseComponent):
    def __init__(
        self,
        paths: ProjectPaths,
        training_config: TrainingConfig,
        task_config: ModelTaskConfig,
        logger
    ) -> None:
        super().__init__(logger)
        self.paths = paths
        self.training_config = training_config
        self.task_config = task_config
        self.validator = DatasetValidator(logger=self.logger)
        self.preprocessor_builder = TabularPreprocessorBuilder(logger=self.logger)
        self.data_splitter = DataSplitter(training_config=self.training_config, logger=self.logger)

        if "logistic_regression" in self.task_config.model_name:
            self.parameter_space = LogisticRegressionClassifierParameterSpace()
            self.trainer = LogisticRegressionClassifierTrainer(
                training_config=self.training_config, logger=self.logger
            )
        else:
            self.parameter_space = XGBoostClassifierParameterSpace()
            self.trainer = XGBoostClassifierTrainer(
                training_config=self.training_config, logger=self.logger
            )
        self.evaluator = ClassificationEvaluator(logger=self.logger)
        self.artifact_manager = ArtifactManager(paths=self.paths, logger=self.logger)

    def run(self, data: pd.DataFrame) -> dict[str, Any]:
        self.logger.info("Running pipeline for task=%s", self.task_config.task_name)
        self.validator.validate_target_column(data=data, target_column=self.task_config.target_column)

        dataset_summary = self.validator.summarize_dataset(
            data=data,
            target_column=self.task_config.target_column,
            task_type="classification"
        )

        features, target, raw_feature_columns = self.validator.build_feature_frame(
            data=data,
            target_column=self.task_config.target_column,
            excluded_columns=self.task_config.excluded_columns
        )

        preprocessor, numeric_columns, categorical_columns = self.preprocessor_builder.build(features=features)

        sort_values = data[self.training_config.sort_column] if self.training_config.sort_column in data.columns else None
        train_features, test_features, train_target, test_target = self.data_splitter.split(
            features=features,
            target=target,
            sort_values=sort_values
        )

        label_encoder = LabelEncoder()
        train_target_encoded = label_encoder.fit_transform(train_target.astype(str))
        test_target_encoded = label_encoder.transform(test_target.astype(str))

        training_pipeline = self.trainer.build_training_pipeline(
            preprocessor=preprocessor,
            task_config=self.task_config
        )

        param_distributions = self.task_config.custom_param_distributions or self.parameter_space.get_search_space()

        search = self.trainer.train(
            pipeline=training_pipeline,
            task_config=self.task_config,
            train_features=train_features,
            train_target=train_target_encoded,
            param_distributions=param_distributions
        )

        best_pipeline = search.best_estimator_
        best_pipeline.label_encoder = label_encoder
        evaluation = self.evaluator.evaluate(
            model=best_pipeline,
            train_features=train_features,
            train_target=train_target_encoded,
            test_features=test_features,
            test_target=test_target_encoded,
            label_encoder=label_encoder
        )

        transformed_feature_names = self._get_transformed_feature_names(best_pipeline=best_pipeline)
        decoded_targets = label_encoder.inverse_transform(test_target_encoded)

        report = {
            "task_info": {
                "task_name": self.task_config.task_name,
                "model_name": self.task_config.model_name,
                "target_column": self.task_config.target_column
            },
            "dataset_summary": dataset_summary,
            "feature_summary": {
                "raw_feature_count": len(raw_feature_columns),
                "raw_feature_columns": raw_feature_columns,
                "numeric_columns": numeric_columns,
                "categorical_columns": categorical_columns,
                "transformed_feature_count": len(transformed_feature_names),
                "transformed_feature_names": transformed_feature_names
            },
            "training_summary": {
                "training_config": asdict(self.training_config),
                "task_config": {
                    "scoring": self.task_config.scoring,
                    "objective": self.task_config.objective,
                    "eval_metric": self.task_config.eval_metric,
                    "excluded_columns": self.task_config.excluded_columns,
                    "label_classes": list(label_encoder.classes_)
                },
                "train_shape": [int(train_features.shape[0]), int(train_features.shape[1])],
                "test_shape": [int(test_features.shape[0]), int(test_features.shape[1])],
                "best_cv_score": float(search.best_score_),
                "best_params": dict(search.best_params_)
            },
            "evaluation": _build_evaluation_report(evaluation),
            "shap_ready": {
                "pipeline_step_names": list(best_pipeline.named_steps.keys()),
                "note": "SHAP is enabled only for arrival and crowd regression tasks."
            }
        }

        saved_paths = self.artifact_manager.save_task_outputs(
            task_config=self.task_config,
            model=best_pipeline,
            report=report,
            test_features=test_features,
            test_target=pd.Series(decoded_targets),
            predictions=evaluation["predictions"],
            label_encoder=None
        )

        report["artifacts"] = {key: str(path) for key, path in saved_paths.items()}
        return to_serializable(report)

    def _get_transformed_feature_names(self, best_pipeline: Pipeline) -> list[str]:
        preprocessor = best_pipeline.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()
        return [str(name) for name in feature_names.tolist()]

class MultiTargetTrainingRunner(BaseComponent):
    def __init__(
            self,
            paths: ProjectPaths,
            training_config: TrainingConfig,
            task_configs: list[ModelTaskConfig],
            logger
        ) -> None:
        super().__init__(logger)
        self.paths = paths
        self.training_config = training_config
        self.task_configs = task_configs
        self.data_loader = DataLoader(data_path=self.paths.processed_data_path, logger=self.logger)
        self.artifact_manager = ArtifactManager(paths=self.paths, logger=self.logger)

    def run(self) -> dict[str, Any]:
        self.paths.create_directories()
        data = self.data_loader.load_csv()

        all_reports: dict[str, Any] = {}
        for task_config in self.task_configs:
            if task_config.task_type == "classification":
                pipeline = TransitClassificationPipeline(
                    paths=self.paths,
                    training_config=self.training_config,
                    task_config=task_config,
                    logger=self.logger
                )
            else:
                pipeline = TransitRegressionPipeline(
                    paths=self.paths,
                    training_config=self.training_config,
                    task_config=task_config,
                    logger=self.logger
                )

            task_report = pipeline.run(data=data)
            summary_report = {key: value for key, value in task_report.items() if key != "artifacts"}
            all_reports[task_config.task_name] = summary_report

        summary = {
            "tasks": all_reports
        }
        summary_path = self.artifact_manager.save_overall_summary(summary=summary)
        summary["summary_path"] = str(summary_path)
        return summary