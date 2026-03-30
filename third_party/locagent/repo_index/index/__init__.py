from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = ["CodeIndex", "IndexSettings", "SimpleFaissVectorStore"]


def __getattr__(name: str) -> Any:
    if name == "CodeIndex":
        return import_module("repo_index.index.code_index").CodeIndex
    if name == "IndexSettings":
        return import_module("repo_index.index.settings").IndexSettings
    if name == "SimpleFaissVectorStore":
        return import_module("repo_index.index.simple_faiss").SimpleFaissVectorStore
    raise AttributeError(f"module 'repo_index.index' has no attribute {name!r}")
