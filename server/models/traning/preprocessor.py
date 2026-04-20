from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .base import BaseComponent


class TabularPreprocessorBuilder(BaseComponent):
    """Builds a ColumnTransformer that handles numeric and categorical columns."""

    def build(
        self, features: pd.DataFrame
    ) -> tuple[ColumnTransformer, list[str], list[str]]:
        numeric_columns = features.select_dtypes(
            include=[np.number, "bool"]
        ).columns.tolist()
        categorical_columns = [
            col for col in features.columns if col not in numeric_columns
        ]

        self.logger.info(
            "Preprocessing plan created. Numeric columns=%d | Categorical columns=%d",
            len(numeric_columns),
            len(categorical_columns),
        )

        numeric_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median"))]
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
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)