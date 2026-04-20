from __future__ import annotations

from pathlib import Path

import pandas as pd

from .base import BaseComponent


class DataLoader(BaseComponent):
    def __init__(self, data_path: Path, logger) -> None:
        super().__init__(logger)
        self.data_path = data_path

    def load_csv(self) -> pd.DataFrame:
        self.logger.info("Loading processed dataset from: %s", self.data_path)

        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Processed data file was not found: {self.data_path}"
            )

        data = pd.read_csv(self.data_path)

        if data.empty:
            raise ValueError("Loaded dataset is empty.")

        self.logger.info("Dataset loaded successfully. Shape: %s", data.shape)
        return data