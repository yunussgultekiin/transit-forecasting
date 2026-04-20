from __future__ import annotations

from typing import Any

from models.config import (
    GRADIENT_BOOSTING_REGRESSOR_PARAM_SPACE,
    LOGISTIC_REGRESSION_CLASSIFIER_PARAM_SPACE,
    XGBOOST_CLASSIFIER_PARAM_SPACE,
    XGBOOST_REGRESSOR_PARAM_SPACE,
)


class XGBoostRegressorParameterSpace:
    def get_search_space(self) -> dict[str, list[Any]]:
        return dict(XGBOOST_REGRESSOR_PARAM_SPACE)


class GradientBoostingRegressorParameterSpace:
    def get_search_space(self) -> dict[str, list[Any]]:
        return dict(GRADIENT_BOOSTING_REGRESSOR_PARAM_SPACE)


class LogisticRegressionClassifierParameterSpace:
    def get_search_space(self) -> dict[str, list[Any]]:
        return dict(LOGISTIC_REGRESSION_CLASSIFIER_PARAM_SPACE)


class XGBoostClassifierParameterSpace:
    def get_search_space(self) -> dict[str, list[Any]]:
        return dict(XGBOOST_CLASSIFIER_PARAM_SPACE)