from __future__ import annotations
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


class TransitModelPredictor:
    """Load a trained joblib pipeline and serve single or batch predictions.

    The class is intentionally stateless after construction: every public
    method is a pure function of its arguments and the loaded pipeline.

    Parameters
    ----------
    model_path : Path
        Path to the serialised sklearn Pipeline produced by ArtifactManager.
    task_name : str
        Human-readable name used in log messages and the response envelope.
        Typically "arrival_delay_model" or "crowd_estimation_model".
    target_column : str
        Name of the variable the model predicts. Used to label the
        prediction field in the output.  E.g. "delay_min" or
        "passengers_waiting".
    """

    def __init__(
        self,
        model_path: Path,
        task_name: str,
        target_column: str,
    ) -> None:
        self.task_name = task_name
        self.target_column = target_column
        self._pipeline: Pipeline = joblib.load(model_path)
        self._required_features: list[str] = self._resolve_required_features()

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run inference on a single observation.

        Parameters
        ----------
        payload : dict[str, Any]
            Flat JSON object with one value per feature.  Unknown extra keys
            are silently ignored so the API can send a unified request body
            to both models.

        Returns
        -------
        dict[str, Any]
            JSON-serialisable response envelope.  The ``prediction`` field
            contains the model output.  Further post-processing (rounding,
            business rules, HTTP wrapping) is the responsibility of the API
            layer.

        Raises
        ------
        ValueError
            If one or more required features are missing from the payload.
        """
        self._validate_payload(payload)
        frame = self._build_dataframe([payload])
        raw_prediction = float(self._pipeline.predict(frame)[0])

        return self._build_response(
            prediction=raw_prediction,
            input_feature_count=len(frame.columns),
            batch_size=1,
        )

    def predict_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run inference on a list of observations in a single model call.

        Parameters
        ----------
        payloads : list[dict[str, Any]]
            Each element is the same structure as the single-predict payload.

        Returns
        -------
        list[dict[str, Any]]
            One response envelope per input observation, preserving order.

        Raises
        ------
        ValueError
            If any observation is missing required features, or the list is
            empty.
        """
        if not payloads:
            raise ValueError("payloads must contain at least one observation.")

        for index, payload in enumerate(payloads):
            try:
                self._validate_payload(payload)
            except ValueError as error:
                raise ValueError(f"Observation at index {index} is invalid: {error}") from error

        frame = self._build_dataframe(payloads)
        raw_predictions = self._pipeline.predict(frame).astype(float)

        return [
            self._build_response(
                prediction=float(raw_predictions[i]),
                input_feature_count=len(frame.columns),
                batch_size=len(payloads),
            )
            for i in range(len(payloads))
        ]

    def required_features(self) -> list[str]:
        """Return the ordered list of features the model expects.

        The list is derived at runtime from the fitted ColumnTransformer
        inside the loaded pipeline, so it always reflects the exact feature
        contract used during training.
        """
        return list(self._required_features)

    def _resolve_required_features(self) -> list[str]:
        """Extract raw input feature names from the fitted preprocessor.

        sklearn's ColumnTransformer exposes ``feature_names_in_`` after
        fitting, which gives us exactly the columns the pipeline consumed
        during training — no manual list maintenance required.
        """
        preprocessor = self._pipeline.named_steps["preprocessor"]
        return list(preprocessor.feature_names_in_)

    def _validate_payload(self, payload: dict[str, Any]) -> None:
        """Raise ValueError listing every missing feature."""
        missing = [f for f in self._required_features if f not in payload]
        if missing:
            raise ValueError(
                f"Missing required features for '{self.task_name}': {missing}"
            )

    def _build_dataframe(self, payloads: list[dict[str, Any]]) -> pd.DataFrame:
        """Create a DataFrame containing only the columns the model requires."""
        return pd.DataFrame(payloads)[self._required_features]

    def _build_response(
        self,
        prediction: float,
        input_feature_count: int,
        batch_size: int,
    ) -> dict[str, Any]:
        """Build the standardised response envelope.

        The envelope is intentionally minimal so the API layer can extend
        it with request IDs, HTTP status codes, or business-level fields
        without coupling this module to transport concerns.
        """
        return {
            "task_name": self.task_name,
            "target_column": self.target_column,
            "prediction": {
                self.target_column: round(prediction, 4),
            },
            "model_meta": {
                "input_feature_count": input_feature_count,
                "batch_size": batch_size,
            },
        }
