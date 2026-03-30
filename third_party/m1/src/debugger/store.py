# debugger/store.py
from __future__ import annotations

import json
import pickle
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


def _json_default(o: Any) -> Any:
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    return str(o)


@dataclass(frozen=True)
class ArtifactPaths:
    """
    兼容两种用法：
    1) tuple 解包：meta, history, checkpoints = default_artifact_paths(...)
    2) dict 风格：paths["history"], paths["checkpoints"]
    """
    meta: Path
    history: Path
    checkpoints: Path

    def __iter__(self) -> Iterator[Path]:
        yield self.meta
        yield self.history
        yield self.checkpoints

    def __getitem__(self, key: str) -> Path:
        if key == "meta":
            return self.meta
        if key == "history":
            return self.history
        if key == "checkpoints":
            return self.checkpoints
        raise KeyError(key)

    def as_dict(self) -> Dict[str, Path]:
        return {"meta": self.meta, "history": self.history, "checkpoints": self.checkpoints}


def make_run_id(prefix: str = "r") -> str:
    # 你也可以不用它，main 里传 --dbg_run_id 就行
    return f"{prefix}{uuid.uuid4().hex[:8]}"


def default_artifact_paths(record_dir: Path) -> ArtifactPaths:
    record_dir = Path(record_dir)
    return ArtifactPaths(
        meta=record_dir / "meta.json",
        history=record_dir / "history.pickle",
        checkpoints=record_dir / "checkpoints.pickle",
    )


def save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def load_json(path: Path) -> Any:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_pickle(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> Any:
    path = Path(path)
    with open(path, "rb") as f:
        return pickle.load(f)
