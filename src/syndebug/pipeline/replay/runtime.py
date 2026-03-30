from __future__ import annotations

from ...common.repo_paths import ensure_repo_on_syspath

ensure_repo_on_syspath()

from syndebug.chief.chief_mapping import map_plan_to_runtime as map_m1_plan_to_runtime
from syndebug.chief.chief_prompt_builder import build_replay_suggestion as build_m1_replay_suggestion
from syndebug.chief.chief_replay_runner import run_static_replay as run_m1_static_replay
from syndebug.chief.chief_swe_mapping import map_plan_to_swe as map_swe_plan_to_runtime
from syndebug.chief.chief_prompt_builder import build_replay_suggestion as build_swe_replay_suggestion
from syndebug.chief.swe_replay_adapter import run_swe_static_replay

__all__ = [
    "map_m1_plan_to_runtime",
    "build_m1_replay_suggestion",
    "run_m1_static_replay",
    "map_swe_plan_to_runtime",
    "build_swe_replay_suggestion",
    "run_swe_static_replay",
]
