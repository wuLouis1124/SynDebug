from __future__ import annotations

from pathlib import Path

from ..common.repo_paths import DATASETS_ROOT


GAIA_ROOT = DATASETS_ROOT / "gaia"


def dataset_root() -> Path:
    return GAIA_ROOT


def split_root(*, year: str = "2023", split: str = "validation") -> Path:
    return GAIA_ROOT / year / split


def metadata_path(*, level: int, year: str = "2023", split: str = "validation") -> Path:
    return split_root(year=year, split=split) / f"metadata.level{level}.parquet"
