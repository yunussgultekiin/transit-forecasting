from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from .base import BaseComponent

class RegressionEvaluator(BaseComponent):
    def evaluate(
        self,
        model: Pipeline,
        test_features: pd.DataFrame,
        test_target: pd.Series,
    ) -> dict[str, Any]:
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


class ClassificationEvaluator(BaseComponent):
    def evaluate(
        self,
        model: Pipeline,
        train_features: pd.DataFrame,
        train_target: np.ndarray,
        test_features: pd.DataFrame,
        test_target: np.ndarray,
        label_encoder: LabelEncoder,
    ) -> dict[str, Any]:
        train_predictions = np.asarray(model.predict(train_features))
        test_predictions = np.asarray(model.predict(test_features))

        train_accuracy = float(accuracy_score(train_target, train_predictions))
        test_accuracy = float(accuracy_score(test_target, test_predictions))
        train_weighted_f1 = float(
            f1_score(train_target, train_predictions, average="weighted")
        )
        test_weighted_f1 = float(
            f1_score(test_target, test_predictions, average="weighted")
        )
        test_macro_f1 = float(
            f1_score(test_target, test_predictions, average="macro")
        )
        f1_gap = float(train_weighted_f1 - test_weighted_f1)

        test_roc_auc_ovr: float | None = None
        if hasattr(model, "predict_proba"):
            try:
                test_proba = model.predict_proba(test_features)
                test_roc_auc_ovr = float(
                    roc_auc_score(
                        test_target, test_proba, multi_class="ovr", average="macro"
                    )
                )
            except ValueError:
                test_roc_auc_ovr = None

        decoded_predictions = label_encoder.inverse_transform(test_predictions)

        self.logger.info(
            "Classification metrics: test_accuracy=%.4f test_weighted_f1=%.4f",
            test_accuracy,
            test_weighted_f1,
        )

        return {
            "metrics": {
                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "train_weighted_f1": train_weighted_f1,
                "test_weighted_f1": test_weighted_f1,
                "test_macro_f1": test_macro_f1,
                "test_roc_auc_ovr": test_roc_auc_ovr,
                "f1_gap": f1_gap,
            },
            "predictions": decoded_predictions,
            "encoded_predictions": test_predictions,
        }