from __future__ import annotations

class BaseComponent:
    def __init__(self, logger) -> None:
        self.logger = logger