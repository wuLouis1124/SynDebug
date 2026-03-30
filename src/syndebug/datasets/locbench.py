from __future__ import annotations

from pathlib import Path

from ..common.repo_paths import DATASETS_ROOT


LOCBENCH_ROOT = DATASETS_ROOT / "locbench"
DEFAULT_LOCBENCH_PARQUET = LOCBENCH_ROOT / "locbench.parquet"


def dataset_root() -> Path:
    return LOCBENCH_ROOT


def default_data_path() -> Path:
    return DEFAULT_LOCBENCH_PARQUET
