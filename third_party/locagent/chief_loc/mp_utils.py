from __future__ import annotations

import logging
from typing import Any

import torch.multiprocessing as mp

logger = logging.getLogger(__name__)


def get_best_mp_context(preferred: str = "fork") -> Any:
    methods: list[str] = []
    if preferred:
        methods.append(preferred)
    methods.extend(["spawn", "forkserver"])

    seen: set[str] = set()
    for method in methods:
        if method in seen:
            continue
        seen.add(method)
        try:
            return mp.get_context(method)
        except ValueError:
            continue

    logger.warning("Falling back to default torch.multiprocessing context")
    return mp.get_context()
