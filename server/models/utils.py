from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np

def to_serializable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_serializable(sub_value) for key, sub_value in value.items()}
    if isinstance(value, list):
        return [to_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [to_serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value

def save_json(data: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(to_serializable(data), indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
