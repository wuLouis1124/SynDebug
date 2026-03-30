from __future__ import annotations

from pathlib import Path

from ..common.repo_paths import DATASETS_ROOT


SWEBENCH_ROOT = DATASETS_ROOT / "swebench"
DEFAULT_TEST_PARQUET = SWEBENCH_ROOT / "test-00000-of-00001.parquet"


def dataset_root() -> Path:
    return SWEBENCH_ROOT


def default_instances_path() -> Path:
    return DEFAULT_TEST_PARQUET
