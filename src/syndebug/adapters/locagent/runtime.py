from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

from ...common.repo_paths import LOGS_ROOT, REPO_ROOT, THIRDPARTY_ROOT, ensure_repo_on_syspath
from ...datasets import locbench_data_path


ensure_repo_on_syspath()

LOCAGENT_SCRIPTS_ROOT = THIRDPARTY_ROOT / "locagent" / "scripts"


def locagent_runtime_root() -> Path:
    return THIRDPARTY_ROOT / "locagent"


def locagent_default_data_path() -> Path:
    return locbench_data_path()


def locagent_default_output_root() -> Path:
    return LOGS_ROOT / "locagent"


def _run_target(target: Path) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    default_data_path = os.getenv("LOCBENCH_DATA_PATH") or str(locagent_default_data_path().resolve())
    default_output_root = os.getenv("LOCAGENT_OUTPUT_ROOT") or str(locagent_default_output_root().resolve())
    if "--data-path" not in sys.argv and "--dataset-name" not in sys.argv:
        sys.argv = [sys.argv[0], "--data-path", default_data_path, *sys.argv[1:]]
    if "--output-root" not in sys.argv:
        sys.argv = [sys.argv[0], "--output-root", default_output_root, *sys.argv[1:]]
    runpy.run_path(str(target), run_name="__main__")


def run_record_main() -> None:
    _run_target(LOCAGENT_SCRIPTS_ROOT / "run_chief_loc_record.py")


def run_static_main() -> None:
    _run_target(LOCAGENT_SCRIPTS_ROOT / "run_chief_loc_static.py")


def run_dynamic_main() -> None:
    _run_target(LOCAGENT_SCRIPTS_ROOT / "run_chief_loc_dynamic.py")


def run_full_main() -> None:
    _run_target(LOCAGENT_SCRIPTS_ROOT / "run_chief_loc_full.py")
