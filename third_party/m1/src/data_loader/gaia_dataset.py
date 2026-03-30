import os
import glob
from pathlib import Path
from typing import Any, Dict, Tuple

from datasets import load_dataset


def pick_field(ex: dict, *names: str, default=None):
    for n in names:
        if n in ex and ex[n] is not None:
            return ex[n]
    return default


def find_parquet(split_root: Path, level: int) -> Path:
    """
    查找 metadata.level{level}.parquet
    """
    pattern = os.path.join(str(split_root), f"metadata.level{level}.parquet")
    candidates = sorted(glob.glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"No parquet found for level {level} under: {split_root}")
    return Path(candidates[0]).resolve()


def load_gaia_example(
    *,
    gaia_root: Path,
    year: str,
    split_name: str,
    index: int,
    level: int,
) -> Tuple[Dict[str, Any], Path, Path]:
    """
    返回: (example dict, parquet_path, split_root)
    """
    split_root = (gaia_root / year / split_name).resolve()
    parquet_path = find_parquet(split_root, level)

    ds = load_dataset("parquet", data_files=str(parquet_path), split="train")
    ex = ds[index]
    return ex, parquet_path, split_root
