from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = ["FileRepository", "Workspace"]


def __getattr__(name: str) -> Any:
    if name == "FileRepository":
        return import_module("repo_index.repository").FileRepository
    if name == "Workspace":
        return import_module("repo_index.workspace").Workspace
    raise AttributeError(f"module 'repo_index' has no attribute {name!r}")
