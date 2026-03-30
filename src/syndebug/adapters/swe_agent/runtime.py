from __future__ import annotations

from pathlib import Path

from ...common.repo_paths import LOGS_ROOT, SCRIPTS_ROOT, THIRDPARTY_ROOT
from ...datasets import swebench_instances_path


def swe_runtime_root() -> Path:
    return THIRDPARTY_ROOT / "SWE-agent"


def swe_instances_path() -> Path:
    return swebench_instances_path()


def swe_log_root(*, verified: bool = True) -> Path:
    return LOGS_ROOT / ("swe_verified" if verified else "swe")


def swe_pipeline_entry_script() -> Path:
    return SCRIPTS_ROOT / "run_all_swe_pipeline.sh"
