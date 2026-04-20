from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from .config import ModelTaskConfig, ProjectPaths, TrainingConfig
from .utils import to_serializable
from .traning import (
    ArtifactManager,
    ClassificationEvaluator,
    DataLoader,
    DatasetValidator,
    DataSplitter,
    GradientBoostingRegressorParameterSpace,
    GradientBoostingRegressorTrainer,
    LogisticRegressionClassifierParameterSpace,
    LogisticRegressionClassifierTrainer,
    RegressionEvaluator,
    TabularPreprocessorBuilder,
    XGBoostClassifierParameterSpace,
    XGBoostClassifierTrainer,
    XGBoostRegressorParameterSpace,
    XGBoostRegressorTrainer,
)


def _build_evaluation_report(evaluation: dict[str, Any]) -> dict[str, Any]:
    excluded_keys = {"predictions", "encoded_predictions"}
    return {key: value for key, value in evaluation.items() if key not in excluded_keys}


class TransitRegressionPipeline:
    def __init__(
        self,
        paths: ProjectPaths,
        training_config: TrainingConfig,
        task_config: ModelTaskConfig,
        logger,
    ) -> None:
        self.logger = logger
        self.paths = paths
        self.training_config = training_config
        self.task_config = task_config

        self.validator = DatasetValidator(logger=logger)
        self.preprocessor_builder = TabularPreprocessorBuilder(logger=logger)
        self.data_splitter = DataSplitter(training_config=training_config, logger=logger)
        self.evaluator = RegressionEvaluator(logger=logger)
        self.artifact_manager = ArtifactManager(paths=paths, logger=logger)

        if "gradient_boosting" in task_config.model_name:
            self.parameter_space = GradientBoostingRegressorParameterSpace()
            self.trainer = GradientBoostingRegressorTrainer(
                training_config=training_config, logger=logger
            )
        else:
            self.parameter_space = XGBoostRegressorParameterSpace()
            self.trainer = XGBoostRegressorTrainer(
                training_config=training_config, logger=logger
            )

    def run(self, data: pd.DataFrame) -> dict[str, Any]:
        self.logger.info("Running pipeline for task=%s", self.task_config.task_name)
        self.validator.validate_target_column(
            data=data, target_column=self.task_config.target_column
        )

        dataset_summary = self.validator.summarize_dataset(
            data=data,
            target_column=self.task_config.target_column,
            task_type="regression",
        )

        features, target, raw_feature_columns = self.validator.build_feature_frame(
            data=data,
            target_column=self.task_config.target_column,
            excluded_columns=self.task_config.excluded_columns,
        )

        preprocessor, numeric_columns, categorical_columns = (
            self.preprocessor_builder.build(features=features)
        )

        sort_values = (
            data[self.training_config.sort_column]
            if self.training_config.sort_column in data.columns
            else None
        )
        train_features, test_features, train_target, test_target = (
            self.data_splitter.split(
                features=features, target=target, sort_values=sort_values
            )
        )

        training_pipeline = self.trainer.build_training_pipeline(
            preprocessor=preprocessor, task_config=self.task_config
        )

        param_distributions = (
            self.task_config.custom_param_distributions
            or self.parameter_space.get_search_space()
        )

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

        transformed_feature_names = self._get_transformed_feature_names(best_pipeline)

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
            "evaluation": _build_evaluation_report(evaluation),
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
        preprocessor = best_pipeline.named_steps["preprocessor"]
        return [str(name) for name in preprocessor.get_feature_names_out().tolist()]


class TransitClassificationPipeline:
    def __init__(
        self,
        paths: ProjectPaths,
        training_config: TrainingConfig,
        task_config: ModelTaskConfig,
        logger,
    ) -> None:
        self.logger = logger
        self.paths = paths
        self.training_config = training_config
        self.task_config = task_config

        self.validator = DatasetValidator(logger=logger)
        self.preprocessor_builder = TabularPreprocessorBuilder(logger=logger)
        self.data_splitter = DataSplitter(training_config=training_config, logger=logger)
        self.evaluator = ClassificationEvaluator(logger=logger)
        self.artifact_manager = ArtifactManager(paths=paths, logger=logger)

        if "logistic_regression" in task_config.model_name:
            self.parameter_space = LogisticRegressionClassifierParameterSpace()
            self.trainer = LogisticRegressionClassifierTrainer(
                training_config=training_config, logger=logger
            )
        else:
            self.parameter_space = XGBoostClassifierParameterSpace()
            self.trainer = XGBoostClassifierTrainer(
                training_config=training_config, logger=logger
            )

    def run(self, data: pd.DataFrame) -> dict[str, Any]:
        self.logger.info("Running pipeline for task=%s", self.task_config.task_name)
        self.validator.validate_target_column(
            data=data, target_column=self.task_config.target_column
        )

        dataset_summary = self.validator.summarize_dataset(
            data=data,
            target_column=self.task_config.target_column,
            task_type="classification",
        )

        features, target, raw_feature_columns = self.validator.build_feature_frame(
            data=data,
            target_column=self.task_config.target_column,
            excluded_columns=self.task_config.excluded_columns,
        )

        preprocessor, numeric_columns, categorical_columns = (
            self.preprocessor_builder.build(features=features)
        )

        sort_values = (
            data[self.training_config.sort_column]
            if self.training_config.sort_column in data.columns
            else None
        )
        train_features, test_features, train_target, test_target = (
            self.data_splitter.split(
                features=features, target=target, sort_values=sort_values
            )
        )

        label_encoder = LabelEncoder()
        train_target_encoded = label_encoder.fit_transform(train_target.astype(str))
        test_target_encoded = label_encoder.transform(test_target.astype(str))

        training_pipeline = self.trainer.build_training_pipeline(
            preprocessor=preprocessor, task_config=self.task_config
        )

        param_distributions = (
            self.task_config.custom_param_distributions
            or self.parameter_space.get_search_space()
        )

        search = self.trainer.train(
            pipeline=training_pipeline,
            task_config=self.task_config,
            train_features=train_features,
            train_target=train_target_encoded,
            param_distributions=param_distributions,
        )

        best_pipeline = search.best_estimator_
        best_pipeline.label_encoder = label_encoder

        evaluation = self.evaluator.evaluate(
            model=best_pipeline,
            train_features=train_features,
            train_target=train_target_encoded,
            test_features=test_features,
            test_target=test_target_encoded,
            label_encoder=label_encoder,
        )

        transformed_feature_names = self._get_transformed_feature_names(best_pipeline)
        decoded_targets = label_encoder.inverse_transform(test_target_encoded)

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
                    "label_classes": list(label_encoder.classes_),
                },
                "train_shape": [int(train_features.shape[0]), int(train_features.shape[1])],
                "test_shape": [int(test_features.shape[0]), int(test_features.shape[1])],
                "best_cv_score": float(search.best_score_),
                "best_params": dict(search.best_params_),
            },
            "evaluation": _build_evaluation_report(evaluation),
            "shap_ready": {
                "pipeline_step_names": list(best_pipeline.named_steps.keys()),
                "note": "SHAP is enabled only for arrival and crowd regression tasks.",
            },
        }

        saved_paths = self.artifact_manager.save_task_outputs(
            task_config=self.task_config,
            model=best_pipeline,
            report=report,
            test_features=test_features,
            test_target=pd.Series(decoded_targets),
            predictions=evaluation["predictions"],
            label_encoder=None,
        )

        report["artifacts"] = {key: str(path) for key, path in saved_paths.items()}
        return to_serializable(report)

    def _get_transformed_feature_names(self, best_pipeline: Pipeline) -> list[str]:
        preprocessor = best_pipeline.named_steps["preprocessor"]
        return [str(name) for name in preprocessor.get_feature_names_out().tolist()]


class MultiTargetTrainingRunner:
    def __init__(
        self,
        paths: ProjectPaths,
        training_config: TrainingConfig,
        task_configs: list[ModelTaskConfig],
        logger,
    ) -> None:
        self.logger = logger
        self.paths = paths
        self.training_config = training_config
        self.task_configs = task_configs
        self.data_loader = DataLoader(
            data_path=self.paths.processed_data_path, logger=self.logger
        )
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
                    logger=self.logger,
                )
            else:
                pipeline = TransitRegressionPipeline(
                    paths=self.paths,
                    training_config=self.training_config,
                    task_config=task_config,
                    logger=self.logger,
                )

            task_report = pipeline.run(data=data)
            summary_report = {
                key: value for key, value in task_report.items() if key != "artifacts"
            }
            all_reports[task_config.task_name] = summary_report

        summary = {"tasks": all_reports}
        summary_path = self.artifact_manager.save_overall_summary(summary=summary)
        summary["summary_path"] = str(summary_path)
        return summary