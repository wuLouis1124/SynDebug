from __future__ import annotations

from pathlib import Path

from ..common.repo_paths import DATASETS_ROOT


ASSISTANTBENCH_ROOT = DATASETS_ROOT / "assistantbench"
ASSISTANTBENCH_GAIA_COMPAT_ROOT = DATASETS_ROOT / "assistantbench_gaia_compat"


def raw_root() -> Path:
    return ASSISTANTBENCH_ROOT


def compat_root() -> Path:
    return ASSISTANTBENCH_GAIA_COMPAT_ROOT


def compat_split_root(*, year: str = "2023", split: str = "validation") -> Path:
    return ASSISTANTBENCH_GAIA_COMPAT_ROOT / year / split


def compat_metadata_path(*, year: str = "2023", split: str = "validation") -> Path:
    return compat_split_root(year=year, split=split) / "metadata.level0.parquet"
