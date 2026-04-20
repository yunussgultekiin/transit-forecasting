from __future__ import annotations
from dataclasses import dataclass

@dataclass(slots=True)
class ServiceError(Exception):
    status_code: int
    detail: str

    def __str__(self) -> str:
        return self.detail

class ServiceUnavailableError(ServiceError):
    def __init__(self, detail: str) -> None:
        super().__init__(status_code=503, detail=detail)

class ResourceNotFoundError(ServiceError):
    def __init__(self, detail: str) -> None:
        super().__init__(status_code=404, detail=detail)

class ContractMismatchError(ServiceError):
    def __init__(self, detail: str) -> None:
        super().__init__(status_code=500, detail=detail)
