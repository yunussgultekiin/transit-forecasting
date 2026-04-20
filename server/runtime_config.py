from __future__ import annotations
import os
from pathlib import Path

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]

def resolve_project_root(project_root: Path | None = None) -> Path:
    if project_root is None:
        return DEFAULT_PROJECT_ROOT
    return Path(project_root).expanduser().resolve()


def resolve_env_path(env_var: str, fallback: Path) -> Path:
    raw_value = os.getenv(env_var)
    if not raw_value:
        return fallback
    return Path(raw_value).expanduser().resolve()