"""Shared SynDebug common helpers."""

from .repo_paths import (
    CONFIGS_ROOT,
    DATASETS_ROOT,
    DOCS_ROOT,
    LOGS_ROOT,
    REPO_ROOT,
    SCRIPTS_ROOT,
    SRC_ROOT,
    THIRDPARTY_ROOT,
    ensure_repo_on_syspath,
    repo_relative,
)

__all__ = [
    "REPO_ROOT",
    "SRC_ROOT",
    "SCRIPTS_ROOT",
    "DATASETS_ROOT",
    "CONFIGS_ROOT",
    "DOCS_ROOT",
    "THIRDPARTY_ROOT",
    "LOGS_ROOT",
    "ensure_repo_on_syspath",
    "repo_relative",
]
