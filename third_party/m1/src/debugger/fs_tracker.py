from __future__ import annotations

import base64
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_index(root: Path) -> Dict[str, str]:
    index: Dict[str, str] = {}
    if not root.exists():
        return index
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            try:
                rel = p.relative_to(root).as_posix()
            except Exception:
                continue
            try:
                index[rel] = _hash_file(p)
            except Exception:
                continue
    return index


def _read_bytes_b64(path: Path) -> str:
    data = path.read_bytes()
    return base64.b64encode(data).decode("ascii")


def _write_bytes_b64(path: Path, data_b64: str) -> None:
    data = base64.b64decode(data_b64.encode("ascii"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@dataclass
class FileDiffTracker:
    root: Path
    diffs: Dict[int, List[Dict[str, Any]]] = field(default_factory=dict)
    _index: Dict[str, str] = field(default_factory=dict)

    def snapshot(self, timestamp: int) -> None:
        root = Path(self.root)
        root.mkdir(parents=True, exist_ok=True)

        current = _build_index(root)
        ops: List[Dict[str, Any]] = []

        prev_paths = set(self._index.keys())
        curr_paths = set(current.keys())

        for rel in sorted(prev_paths - curr_paths):
            ops.append({"op": "delete", "path": rel})

        for rel in sorted(curr_paths):
            prev_hash = self._index.get(rel)
            curr_hash = current.get(rel)
            if prev_hash != curr_hash:
                abs_path = root / rel
                try:
                    data_b64 = _read_bytes_b64(abs_path)
                except Exception:
                    continue
                ops.append(
                    {
                        "op": "add" if prev_hash is None else "modify",
                        "path": rel,
                        "data_b64": data_b64,
                    }
                )

        self.diffs[int(timestamp)] = ops
        self._index = current

    def iter_ops_up_to(self, cutoff: int) -> Iterable[Dict[str, Any]]:
        for ts in sorted(self.diffs.keys()):
            if ts > cutoff:
                break
            for op in self.diffs[ts]:
                yield op


def _clear_dir(root: Path) -> None:
    root = Path(root)
    if not root.exists():
        root.mkdir(parents=True, exist_ok=True)
        return
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for name in filenames:
            try:
                (Path(dirpath) / name).unlink()
            except Exception:
                pass
        for name in dirnames:
            try:
                (Path(dirpath) / name).rmdir()
            except Exception:
                pass


def restore_fs_state(root: Path, diffs: Dict[int, List[Dict[str, Any]]], cutoff: int) -> None:
    root = Path(root)
    _clear_dir(root)
    tracker = FileDiffTracker(root)
    tracker.diffs = diffs
    for op in tracker.iter_ops_up_to(cutoff):
        rel = op.get("path")
        if not isinstance(rel, str):
            continue
        abs_path = root / rel
        if op.get("op") == "delete":
            try:
                abs_path.unlink()
            except Exception:
                pass
            continue
        data_b64 = op.get("data_b64")
        if isinstance(data_b64, str):
            _write_bytes_b64(abs_path, data_b64)
