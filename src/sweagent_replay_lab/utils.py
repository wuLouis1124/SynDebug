from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping, Sequence


def utcnow_iso() -> str:
    """Return a UTC timestamp in ISO-8601 format."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def json_dumps_canonical(obj: Any) -> str:
    """Deterministic JSON serialization used for hashing."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def stable_hash(obj: Any) -> str:
    """Stable SHA256 hash over a canonical JSON representation."""
    payload = json_dumps_canonical(to_jsonable(obj))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\b"
)
_LS_TIMESTAMP_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+\d{2}:\d{2}\b"
)
_HEX_ADDRESS_RE = re.compile(r"0x[0-9a-fA-F]+")
_DETACHED_HEAD_RE = re.compile(r"(?<=\[detached HEAD )[0-9a-f]{7,40}(?=\])")
_HEAD_IS_NOW_AT_RE = re.compile(r"(?<=HEAD is now at )[0-9a-f]{7,40}\b")


def normalize_replay_object(obj: Any) -> Any:
    """
    Normalize non-semantic runtime noise before replay hashing.

    The current main source of drift is shell observation text that embeds
    wall-clock timestamps (for example `ls -la` output). These variations
    should not invalidate prefix replay.
    """
    obj = to_jsonable(obj)
    if isinstance(obj, str):
        text = _ISO_TIMESTAMP_RE.sub("<ISO_TIMESTAMP>", obj)
        text = _LS_TIMESTAMP_RE.sub("<LS_TIMESTAMP>", text)
        text = _HEX_ADDRESS_RE.sub("0x<ADDR>", text)
        text = _DETACHED_HEAD_RE.sub("<COMMIT>", text)
        text = _HEAD_IS_NOW_AT_RE.sub("<COMMIT>", text)
        return text
    if isinstance(obj, Mapping):
        return {str(k): normalize_replay_object(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize_replay_object(v) for v in obj]
    return obj


def stable_replay_hash(obj: Any) -> str:
    """Stable hash after replay-oriented normalization."""
    payload = json_dumps_canonical(normalize_replay_object(obj))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_primitive(obj: Any) -> bool:
    return obj is None or isinstance(obj, (str, int, float, bool))


def to_jsonable(obj: Any) -> Any:
    """
    Best-effort conversion to JSON-serializable structures.

    This function is intentionally defensive because different SWE-agent / LLM
    client versions may return a mix of dicts, pydantic models, or custom
    objects. We aim to preserve structure while avoiding crashes.
    """
    if _is_primitive(obj):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]

    # Pydantic v2
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        try:
            return to_jsonable(model_dump())
        except Exception:
            pass

    # Pydantic v1
    dict_method = getattr(obj, "dict", None)
    if callable(dict_method):
        try:
            return to_jsonable(dict_method())
        except Exception:
            pass

    # Generic object with __dict__
    if hasattr(obj, "__dict__"):
        try:
            return {
                str(k): to_jsonable(v)
                for k, v in vars(obj).items()
                if not k.startswith("_")
            }
        except Exception:
            pass

    # Fallback to string representation for unknown objects.
    return repr(obj)


class AttrDict(dict):
    """
    Dictionary with attribute access.

    This is used to replay recorded responses while remaining compatible with
    common access patterns like `response.choices[0].message.content`.
    """

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        return _to_attrdict(value)

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _to_attrdict(obj: Any) -> Any:
    if isinstance(obj, AttrDict):
        return obj
    if isinstance(obj, Mapping):
        return AttrDict({k: _to_attrdict(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_attrdict(v) for v in obj]
    return obj


def as_attrdict(obj: Any) -> Any:
    """Public helper to convert nested mappings into AttrDict recursively."""
    return _to_attrdict(obj)


def tokenize_args(args_str: str | None) -> list[str]:
    """Split a CLI-style argument string into tokens."""
    if not args_str:
        return []
    posix = os.name != "nt"
    return shlex.split(args_str, posix=posix)


class TeeStream:
    """A stream that writes to both a file and an underlying stream."""

    def __init__(self, file_path: Path, stream: Any) -> None:
        self._stream = stream
        ensure_dir(file_path.parent)
        self._file = file_path.open("a", encoding="utf-8", errors="replace")

    def write(self, data: str) -> int:
        self._file.write(data)
        self._file.flush()
        return self._stream.write(data)

    def flush(self) -> None:
        self._file.flush()
        self._stream.flush()

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._file.close()


@contextlib.contextmanager
def tee_stdout_stderr(stdout_path: Path, stderr_path: Path):
    """
    Redirect stdout/stderr to files while still echoing to the console.
    """
    original_out = sys.stdout
    original_err = sys.stderr
    tee_out = TeeStream(stdout_path, original_out)
    tee_err = TeeStream(stderr_path, original_err)
    sys.stdout = tee_out
    sys.stderr = tee_err
    try:
        yield
    finally:
        sys.stdout = original_out
        sys.stderr = original_err
        tee_out.close()
        tee_err.close()


def print_tree(root: Path, max_depth: int = 2) -> str:
    """Return a shallow directory tree for debugging missing artifacts."""
    root = root.resolve()
    lines: list[str] = [f"{root}"]

    def _walk(path: Path, depth: int) -> None:
        if depth >= max_depth:
            return
        try:
            entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name))
        except FileNotFoundError:
            return
        for entry in entries:
            indent = "  " * (depth + 1)
            suffix = "/" if entry.is_dir() else ""
            lines.append(f"{indent}{entry.name}{suffix}")
            if entry.is_dir():
                _walk(entry, depth + 1)

    _walk(root, 0)
    return "\n".join(lines)


def find_console_script_entry_point(name: str) -> tuple[str, str] | None:
    """
    Return (module, attr) for a console_script entry point if available.
    """
    try:
        entry_points = importlib.metadata.entry_points()
    except Exception:
        return None

    # Python 3.10 / 3.11 compatibility
    candidates: Iterable[Any]
    if hasattr(entry_points, "select"):
        candidates = entry_points.select(group="console_scripts", name=name)
    else:
        candidates = [
            ep for ep in entry_points.get("console_scripts", []) if ep.name == name
        ]

    for ep in candidates:
        value = ep.value  # e.g. "sweagent.cli:main"
        if ":" in value:
            module, attr = value.split(":", 1)
        else:
            module, attr = value, "main"
        return module, attr
    return None


_DEPTH_VAR: contextvars.ContextVar[int] = contextvars.ContextVar(
    "sweagent_replay_lab_depth", default=0
)


@contextlib.contextmanager
def recursion_guard() -> Iterable[int]:
    """
    Context manager that tracks nesting depth across patched call sites.

    We only want to count a single "LLM step" for a top-level call even if
    multiple patched functions call each other.
    """
    depth = _DEPTH_VAR.get()
    token = _DEPTH_VAR.set(depth + 1)
    try:
        yield depth
    finally:
        _DEPTH_VAR.reset(token)
