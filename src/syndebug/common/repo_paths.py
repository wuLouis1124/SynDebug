from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
DATASETS_ROOT = REPO_ROOT / "datasets"
CONFIGS_ROOT = REPO_ROOT / "configs"
DOCS_ROOT = REPO_ROOT / "docs"
THIRDPARTY_ROOT = REPO_ROOT / "third_party"
LOGS_ROOT = REPO_ROOT / "logs"


def ensure_repo_on_syspath() -> None:
    for path in (REPO_ROOT, SRC_ROOT):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


def repo_relative(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except Exception:
        return str(resolved)
