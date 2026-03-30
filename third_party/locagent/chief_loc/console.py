from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path
from typing import Any

from .path_utils import relativize_payload

CONSOLE_LOG_MODES = ("quiet", "pipeline", "round")


def configure_console_logging(
    *,
    mode: str = "pipeline",
    log_level: str = "INFO",
    output_root: str | Path | None = None,
) -> logging.Logger:
    resolved_mode = str(mode or "pipeline").strip().lower()
    if resolved_mode not in CONSOLE_LOG_MODES:
        resolved_mode = "pipeline"

    if output_root is not None:
        mpl_dir = Path(output_root).resolve() / ".mplconfig"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    warnings.filterwarnings("ignore", message="Matplotlib created a temporary cache directory.*")

    root_level = logging.ERROR if resolved_mode == "quiet" else logging.WARNING
    logging.basicConfig(level=root_level, format="%(asctime)s %(levelname)s %(message)s")

    noisy_loggers = [
        "httpx",
        "httpcore",
        "openai",
        "LiteLLM",
        "litellm",
        "matplotlib",
        "urllib3",
    ]
    noisy_level = logging.ERROR if resolved_mode == "quiet" else logging.WARNING
    for name in noisy_loggers:
        logging.getLogger(name).setLevel(noisy_level)

    logger = logging.getLogger("chief_loc.console")
    logger.handlers = []
    logger.propagate = False
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, str(log_level).upper(), logging.INFO))
    return logger


def should_log_pipeline(mode: str) -> bool:
    return str(mode or "").strip().lower() in {"pipeline", "round"}


def should_log_round(mode: str) -> bool:
    return str(mode or "").strip().lower() == "round"


def emit_short_summary(
    logger: logging.Logger,
    *,
    title: str,
    summary: dict[str, Any],
) -> None:
    payload = {
        "title": title,
        "counts": summary.get("counts"),
        "summary_jsonl": summary.get("summary_jsonl"),
        "result_summary_file": summary.get("result_summary_file"),
        "manifest_file": summary.get("manifest_file"),
        "summary_file": summary.get("summary_file"),
    }
    logger.info(json.dumps(relativize_payload(payload), ensure_ascii=False))
