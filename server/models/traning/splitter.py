from __future__ import annotations

from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split

from models.config import (
    SPLIT_METHOD_CHRONOLOGICAL,
    SPLIT_METHOD_RANDOM,
    TrainingConfig,
)

from .base import BaseComponent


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
                features, target, test_size=test_size, random_state=random_state
            )

        if split_method != SPLIT_METHOD_CHRONOLOGICAL:
            raise ValueError(
                "Unsupported split_method. Use 'random' or 'chronological'."
            )

        if sort_values is None:
            raise ValueError(
                "sort_values must be provided for chronological splitting."
            )

        ordering = self._build_chronological_index(sort_values=sort_values)
        ordered_features = features.loc[ordering].reset_index(drop=True)
        ordered_target = target.loc[ordering].reset_index(drop=True)

        split_index = int(len(ordered_features) * (1 - test_size))
        train_features = ordered_features.iloc[:split_index].copy()
        test_features = ordered_features.iloc[split_index:].copy()
        train_target = ordered_target.iloc[:split_index].copy()
        test_target = ordered_target.iloc[split_index:].copy()

        self.logger.info(
            "Train shape: %s | Test shape: %s",
            train_features.shape,
            test_features.shape,
        )
        return train_features, test_features, train_target, test_target

    def _build_chronological_index(self, sort_values: pd.Series) -> pd.Index:
        parsed_values = pd.to_datetime(sort_values, errors="coerce")
        if parsed_values.isna().all():
            raise ValueError(
                "Chronological split failed because the sort column "
                "could not be parsed as datetime."
            )

        valid_mask = parsed_values.notna()
        if not valid_mask.all():
            missing_count = int((~valid_mask).sum())
            raise ValueError(
                f"Chronological split failed because {missing_count} "
                "sort values could not be parsed."
            )

        return parsed_values.sort_values(kind="stable").index