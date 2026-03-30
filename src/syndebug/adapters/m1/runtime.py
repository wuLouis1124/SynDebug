from __future__ import annotations

import runpy
import sys
from pathlib import Path

from ...common.repo_paths import LOGS_ROOT, REPO_ROOT, SCRIPTS_ROOT, ensure_repo_on_syspath
from ...datasets import compat_root as assistantbench_compat_root
from ...datasets import gaia_root


ensure_repo_on_syspath()

GAIA_DYNAMIC_SCRIPT = SCRIPTS_ROOT / "run_all_gaia_dynamic.sh"
GAIA_RECORD_ONLY_SCRIPT = SCRIPTS_ROOT / "run_all_gaia_record_only.py"


def gaia_dataset_root() -> Path:
    return gaia_root()


def assistantbench_dataset_root() -> Path:
    return assistantbench_compat_root()


def gaia_log_root() -> Path:
    return LOGS_ROOT / "gaia"


def assistantbench_log_root() -> Path:
    return LOGS_ROOT / "assistantbench"


def gaia_dynamic_entry_script() -> Path:
    return GAIA_DYNAMIC_SCRIPT


def run_gaia_record_only_main() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    runpy.run_path(str(GAIA_RECORD_ONLY_SCRIPT), run_name="__main__")
