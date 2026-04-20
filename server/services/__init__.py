"""Service layer for feature building, prediction, and explainability."""

from __future__ import annotations

import logging
from logging_config import BACKEND_LOGGER_NAME, configure_logging


def get_logger(name: str | None = None) -> logging.Logger:
	configure_logging()
	return logging.getLogger(name or BACKEND_LOGGER_NAME)


__all__ = ["get_logger"]
