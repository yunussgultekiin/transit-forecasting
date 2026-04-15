from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any
import numpy as np


class LoggerManager:
    """Create and return a project logger."""

    def __init__(self, logger_name: str = "predictive_transit_training", log_level: int = logging.INFO) -> None:
        self.logger_name = logger_name
        self.log_level = log_level

    def get_logger(self) -> logging.Logger:
        """Build a configured logger instance."""
        logger = logging.getLogger(self.logger_name)

        if logger.handlers:
            return logger

        logger.setLevel(self.log_level)

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(self.log_level)
        stream_handler.setFormatter(formatter)

        logger.addHandler(stream_handler)
        logger.propagate = False
        return logger


def to_serializable(value: Any) -> Any:
    """Convert nested Python, NumPy, and pandas-friendly values into JSON-safe objects.

    Parameters
    ----------
    value : Any
        Any object that may contain NumPy scalar values or nested collections.

    Returns
    -------
    Any
        JSON-serializable object.
    """
    if isinstance(value, dict):
        return {str(key): to_serializable(sub_value) for key, sub_value in value.items()}
    if isinstance(value, list):
        return [to_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [to_serializable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def save_json(data: dict[str, Any], output_path: Path) -> None:
    """Save a dictionary to a UTF-8 encoded JSON file.

    Parameters
    ----------
    data : dict[str, Any]
        Dictionary to write.
    output_path : Path
        Destination file path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(to_serializable(data), indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
