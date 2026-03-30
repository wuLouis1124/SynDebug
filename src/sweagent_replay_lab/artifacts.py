from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .utils import ensure_dir, print_tree, to_jsonable


@dataclass
class RunPaths:
    run_root: Path
    record_dir: Path
    replay_dir: Path
    record_attempts_dir: Path
    replay_attempts_dir: Path


def get_run_paths(run_id: str, runs_root: Path | None = None) -> RunPaths:
    if runs_root is None:
        runs_root_raw = str(os.environ.get("CHIEF_SWE_RUNS_ROOT") or "").strip()
        runs_root = Path(runs_root_raw).resolve() if runs_root_raw else Path("runs").resolve()
    else:
        runs_root = runs_root.resolve()
    run_root = ensure_dir(runs_root / run_id).resolve()
    record_dir = ensure_dir(run_root / "record")
    replay_dir = ensure_dir(run_root / "replay")
    record_attempts_dir = ensure_dir(run_root / "record_attempts")
    replay_attempts_dir = ensure_dir(run_root / "replay_attempts")
    return RunPaths(
        run_root=run_root,
        record_dir=record_dir,
        replay_dir=replay_dir,
        record_attempts_dir=record_attempts_dir,
        replay_attempts_dir=replay_attempts_dir,
    )


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, ensure_ascii=False, indent=2)


def _deep_find_bool(data: Any, keys: Iterable[str]) -> bool | None:
    if isinstance(data, dict):
        for key in keys:
            value = data.get(key)
            if isinstance(value, bool):
                return value
        for value in data.values():
            found = _deep_find_bool(value, keys)
            if isinstance(found, bool):
                return found
    elif isinstance(data, list):
        for value in data:
            found = _deep_find_bool(value, keys)
            if isinstance(found, bool):
                return found
    return None


def infer_resolved_from_trajectory(traj_path: Path) -> bool | None:
    """
    Best-effort extraction of a resolved flag from a trajectory-like JSON file.
    """
    try:
        text = traj_path.read_text(encoding="utf-8", errors="replace")
        data = json.loads(text)
    except Exception:
        return None
    return _deep_find_bool(data, keys=["resolved", "is_resolved", "success"])


def find_latest_trajectory(search_root: Path, since_ts: float | None = None) -> Path:
    """
    Locate the most recent trajectory artifact.

    We intentionally do not assume a fixed path because different SWE-agent
    versions place trajectories in different directories.
    """
    patterns = [
        "*.traj",
        "*.traj.json",
        "*.trajectory.json",
        "*trajectory*.json",
        "*traj*.json",
    ]
    candidates: list[Path] = []
    for pattern in patterns:
        candidates.extend(search_root.rglob(pattern))
    candidates = [p for p in candidates if p.is_file()]

    if since_ts is not None:
        candidates = [
            p for p in candidates if p.stat().st_mtime >= float(since_ts) - 1.0
        ]

    if not candidates:
        tree = print_tree(search_root, max_depth=2)
        raise FileNotFoundError(
            "Could not find a trajectory artifact. Directory tree:\n" + tree
        )

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def copy_trajectory_to_standard_name(src: Path, dest_dir: Path) -> Path:
    dest_dir = ensure_dir(dest_dir)
    dest = dest_dir / "trajectory.json"
    shutil.copy2(src, dest)
    return dest


def _clear_known_files(dest_dir: Path, filenames: Iterable[str]) -> None:
    for name in filenames:
        path = dest_dir / name
        if path.exists() and path.is_file():
            path.unlink()


def promote_attempt(attempt_dir: Path, dest_dir: Path, filenames: Iterable[str]) -> None:
    """
    Copy selected artifacts from an attempt directory into the canonical
    record/replay directory.
    """
    dest_dir = ensure_dir(dest_dir)
    _clear_known_files(dest_dir, filenames)
    for name in filenames:
        src = attempt_dir / name
        if src.exists():
            shutil.copy2(src, dest_dir / name)
