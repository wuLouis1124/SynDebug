from __future__ import annotations

from ...common.repo_paths import ensure_repo_on_syspath

ensure_repo_on_syspath()

from syndebug.chief.chief_adapter import (
    derive_run_artifacts as derive_m1_run_artifacts,
    load_chief_result as load_m1_chief_result,
    run_chief_analysis as run_m1_static_analysis,
)
from syndebug.chief.chief_swe_adapter import (
    load_chief_result as load_swe_chief_result,
    run_chief_analysis_from_swe_run as run_swe_static_analysis,
    run_swe_record as run_swe_record_stage,
)

__all__ = [
    "derive_m1_run_artifacts",
    "load_m1_chief_result",
    "run_m1_static_analysis",
    "load_swe_chief_result",
    "run_swe_record_stage",
    "run_swe_static_analysis",
]
