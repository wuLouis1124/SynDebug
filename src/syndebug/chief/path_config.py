from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
AGDEBUGGER_SRC_ROOT = SRC_ROOT / "agdebugger" / "src"

# Legacy CHIEF method core copied into the reproducibility repo.
CHIEF_ROOT = PROJECT_ROOT / "src" / "syndebug" / "pipeline" / "legacy_chief"
CHIEF_SCRIPT = CHIEF_ROOT / "CHIEF.py"

# SWE runtime layout inside the reproducibility repo.
CHIEF_SWE_ROOT = PROJECT_ROOT
CHIEF_SWE_SRC = SRC_ROOT
SWE_AGENT_ROOT = PROJECT_ROOT / "third_party" / "SWE-agent"

# Other vendored runtimes.
M1_ROOT = PROJECT_ROOT / "third_party" / "m1"
M1_SRC_ROOT = M1_ROOT / "src"
LOCAGENT_ROOT = PROJECT_ROOT / "third_party" / "locagent"


def ensure_project_sys_paths(*, include_agdebugger: bool = False, include_m1_src: bool = False) -> None:
    candidates = [PROJECT_ROOT, SRC_ROOT]
    if include_agdebugger:
        candidates.append(AGDEBUGGER_SRC_ROOT)
    if include_m1_src:
        candidates.append(M1_SRC_ROOT)

    for candidate in candidates:
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)
