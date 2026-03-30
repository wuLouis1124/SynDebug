from __future__ import annotations

from pathlib import Path
from typing import Any

from util.env_loader import get_project_root


PROJECT_ROOT = get_project_root().resolve()

_EXACT_PATH_KEYS = {
    "data_path",
    "source_path",
    "target_path",
    "summary_path",
    "summary_jsonl",
    "summary_file",
    "manifest_file",
    "result_summary_file",
    "record_dir",
    "run_dir",
    "output_path",
    "steps_json",
    "sample_dir",
}
_PATH_KEY_SUFFIXES = ("_file", "_dir", "_root")


def to_project_relative_str(path_value: str | Path | None) -> str | None:
    if path_value is None:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except Exception:
        return str(path_value)


def _is_path_key(key: str | None) -> bool:
    if not key:
        return False
    return key in _EXACT_PATH_KEYS or key.endswith(_PATH_KEY_SUFFIXES)


def relativize_payload(payload: Any, *, key: str | None = None) -> Any:
    if isinstance(payload, Path):
        return to_project_relative_str(payload)
    if isinstance(payload, dict):
        return {k: relativize_payload(v, key=str(k)) for k, v in payload.items()}
    if isinstance(payload, list):
        return [relativize_payload(item, key=key) for item in payload]
    if isinstance(payload, tuple):
        return [relativize_payload(item, key=key) for item in payload]
    if isinstance(payload, str) and _is_path_key(key):
        return to_project_relative_str(payload)
    return payload
