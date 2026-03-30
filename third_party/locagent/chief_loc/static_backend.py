from __future__ import annotations

from pathlib import Path
from typing import Any

from .chief_static import run_chief_static_for_record_dir, step6_generate_plan_for_candidate

SUPPORTED_STATIC_BACKENDS = {"chief"}


def normalize_static_backend(value: str | None) -> str:
    backend = str(value or "chief").strip().lower() or "chief"
    if backend not in SUPPORTED_STATIC_BACKENDS:
        raise ValueError(f"Unsupported static backend: {backend}")
    return backend


def backend_static_dir_name(backend: str) -> str:
    backend = normalize_static_backend(backend)
    return "chief_static"


def backend_initial_static_dir_name(backend: str) -> str:
    backend = normalize_static_backend(backend)
    return "initial_chief_static"


def run_static_backend_for_record_dir(
    record_dir: str | Path,
    *,
    backend: str = "chief",
    model: str | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    compact_cfg: dict[str, Any] | None = None,
    failure_memory: dict[str, Any] | None = None,
    success_gate_metric: str | None = None,
) -> dict[str, Any]:
    normalized = normalize_static_backend(backend)
    return run_chief_static_for_record_dir(
        record_dir,
        model=model,
        output_dir=output_dir,
        overwrite=overwrite,
        compact_cfg=compact_cfg,
        failure_memory=failure_memory,
    )


def generate_plan_for_candidate(
    *,
    backend: str = "chief",
    static_result: dict[str, Any],
    chief_payload: dict[str, Any],
    target_step_id: int,
    failure_memory: dict[str, Any] | None = None,
    model: str | None = None,
    use_type_guidance: bool = True,
) -> dict[str, Any]:
    normalized = normalize_static_backend(backend)
    return step6_generate_plan_for_candidate(
        history_text=chief_payload.get("history") or [],
        question=str(chief_payload.get("question") or ""),
        ground_truth=str(chief_payload.get("ground_truth") or ""),
        candidate_set=static_result.get("step5") or {},
        target_step_id=target_step_id,
        raw_history_text=chief_payload.get("history") or [],
        failure_memory=failure_memory,
        use_type_guidance=use_type_guidance,
    )
