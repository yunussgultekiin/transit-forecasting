from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from models.config import (
    LOGISTIC_REGRESSION_MAX_ITER,
    ModelTaskConfig,
    SPLIT_METHOD_CHRONOLOGICAL,
    TrainingConfig,
    XGBOOST_REGRESSOR_EVAL_METRIC,
    XGBOOST_REGRESSOR_OBJECTIVE,
    XGBOOST_TREE_METHOD,
    XGBOOST_VALIDATE_PARAMETERS,
    XGBOOST_VERBOSITY,
)

from .base import BaseComponent


class _BaseTrainer(BaseComponent):
    """Shared RandomizedSearchCV logic for all trainers."""

    def __init__(self, training_config: TrainingConfig, logger) -> None:
        super().__init__(logger)
        self.training_config = training_config

    def train(
        self,
        pipeline: Pipeline,
        task_config: ModelTaskConfig,
        train_features: pd.DataFrame,
        train_target: pd.Series | np.ndarray,
        param_distributions: dict[str, list[Any]],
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
            refit=True,
        )

        self.logger.info(
            "Starting RandomizedSearchCV for task=%s", task_config.task_name
        )
        search.fit(train_features, train_target)
        self.logger.info(
            "Training completed for task=%s", task_config.task_name
        )
        self.logger.info("Best CV score: %.6f", float(search.best_score_))
        self.logger.info("Best parameters: %s", search.best_params_)
        return search

    def _build_cv_strategy(self) -> KFold | TimeSeriesSplit:
        if self.training_config.split_method == SPLIT_METHOD_CHRONOLOGICAL:
            return TimeSeriesSplit(
                n_splits=self.training_config.cv,
                gap=self.training_config.time_series_gap,
            )
        return KFold(
            n_splits=self.training_config.cv,
            shuffle=True,
            random_state=self.training_config.random_state,
        )


class XGBoostRegressorTrainer(_BaseTrainer):
    def build_model(self, task_config: ModelTaskConfig) -> xgb.XGBRegressor:
        return xgb.XGBRegressor(
            objective=XGBOOST_REGRESSOR_OBJECTIVE,
            eval_metric=XGBOOST_REGRESSOR_EVAL_METRIC,
            random_state=self.training_config.random_state,
            n_jobs=self.training_config.n_jobs,
            tree_method=XGBOOST_TREE_METHOD,
            validate_parameters=XGBOOST_VALIDATE_PARAMETERS,
            verbosity=XGBOOST_VERBOSITY,
        )

    def build_training_pipeline(
        self,
        preprocessor: ColumnTransformer,
        task_config: ModelTaskConfig,
    ) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", self.build_model(task_config=task_config)),
            ]
        )


class GradientBoostingRegressorTrainer(_BaseTrainer):
    def build_model(
        self, task_config: ModelTaskConfig
    ) -> GradientBoostingRegressor:
        return GradientBoostingRegressor(
            random_state=self.training_config.random_state
        )

    def build_training_pipeline(
        self,
        preprocessor: ColumnTransformer,
        task_config: ModelTaskConfig,
    ) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", self.build_model(task_config=task_config)),
            ]
        )


class LogisticRegressionClassifierTrainer(_BaseTrainer):
    def build_model(self) -> LogisticRegression:
        return LogisticRegression(
            random_state=self.training_config.random_state,
            max_iter=LOGISTIC_REGRESSION_MAX_ITER,
        )

    def build_training_pipeline(
        self,
        preprocessor: ColumnTransformer,
        task_config: ModelTaskConfig,
    ) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("scaler", StandardScaler()),
                ("model", self.build_model()),
            ]
        )


class XGBoostClassifierTrainer(_BaseTrainer):
    def build_model(self, task_config: ModelTaskConfig) -> xgb.XGBClassifier:
        return xgb.XGBClassifier(
            objective=task_config.objective,
            eval_metric=task_config.eval_metric,
            random_state=self.training_config.random_state,
            n_jobs=self.training_config.n_jobs,
            tree_method=XGBOOST_TREE_METHOD,
            validate_parameters=XGBOOST_VALIDATE_PARAMETERS,
            verbosity=XGBOOST_VERBOSITY,
        )

    def build_training_pipeline(
        self,
        preprocessor: ColumnTransformer,
        task_config: ModelTaskConfig,
    ) -> Pipeline:
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", self.build_model(task_config=task_config)),
            ]
        )