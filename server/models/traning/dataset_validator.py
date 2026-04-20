from __future__ import annotations
from typing import Any, Optional
import pandas as pd
from .base import BaseComponent

class DatasetValidator(BaseComponent):
    def validate_target_column(self, data: pd.DataFrame, target_column: str) -> None:
        if target_column not in data.columns:
            raise ValueError(
                f"Target column '{target_column}' was not found in the dataset."
            )

    def build_feature_frame(
        self,
        data: pd.DataFrame,
        target_column: str,
        excluded_columns: Optional[list[str]] = None,
    ) -> tuple[pd.DataFrame, pd.Series, list[str]]:
        excluded = set(excluded_columns or [])
        excluded.add(target_column)

        feature_columns = [col for col in data.columns if col not in excluded]
        if not feature_columns:
            raise ValueError("No usable feature columns remain after exclusions.")

        features = data[feature_columns].copy()
        target = data[target_column].copy()

        if target.isna().any():
            raise ValueError(
                f"Target column '{target_column}' contains missing values."
            )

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
        task_type: str = "regression",
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {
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
                "target_max": float(numeric_target.max()),
            }
        )
        return summary