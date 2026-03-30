from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

BOOTSTRAP_ROOT = Path(__file__).resolve().parents[3]
if str(BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_ROOT))

from syndebug.chief.path_config import CHIEF_SCRIPT, ensure_project_sys_paths

ensure_project_sys_paths()

from m1_runtime_debugger.env import load_project_dotenv

load_project_dotenv()


def _load_chief_module():
    spec = importlib.util.spec_from_file_location("chief_step6_planner_module", CHIEF_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load CHIEF module from {CHIEF_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_semantic_history(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _to_chief_history(runtime_history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(runtime_history):
        if not isinstance(item, dict):
            continue
        step_idx = item.get("step_idx")
        if not isinstance(step_idx, int):
            step_idx = idx
        out.append(
            {
                "content": str(item.get("content") or ""),
                "role": str(item.get("role") or "unknown"),
                "step": f"step{step_idx}",
            }
        )
    return out


def _resolve_model_name(model: str | None = None) -> str:
    resolved = (
        model
        or os.getenv("CHIEF_STEP6_MODEL")
        or os.getenv("CHIEF_ORACLE_MODEL")
        or os.getenv("CHIEF_MODEL")
        or os.getenv("OPENAI_MODEL")
        or os.getenv("MODEL_NAME")
    )
    if not resolved or not str(resolved).strip():
        raise RuntimeError("Missing model for on-demand Step 6 plan generation")
    return str(resolved).strip()


def _candidate_rank_lookup(chief_result: Dict[str, Any]) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for idx, candidate in enumerate(((chief_result.get("step5") or {}).get("candidate_error_steps") or [])):
        if not isinstance(candidate, dict):
            continue
        step_id = candidate.get("step_id")
        if isinstance(step_id, int) and step_id not in out:
            out[step_id] = idx
    return out


def _sort_cached_plans(chief_result: Dict[str, Any]) -> None:
    final_pred = chief_result.get("final_pred") or {}
    plans = final_pred.get("injection_plans")
    if not isinstance(plans, list):
        return
    rank_lookup = _candidate_rank_lookup(chief_result)

    def _sort_key(plan: Dict[str, Any]) -> tuple[int, int]:
        step_id = plan.get("step_id")
        rank = rank_lookup.get(step_id, 10**9)
        return (rank, int(step_id) if isinstance(step_id, int) else 10**9)

    plans.sort(key=lambda item: _sort_key(item if isinstance(item, dict) else {}))


def _failure_memory_digest(failure_memory: Dict[str, Any] | None) -> str:
    if not isinstance(failure_memory, dict) or not failure_memory:
        return ""
    return json.dumps(failure_memory, ensure_ascii=False, sort_keys=True)


def ensure_step6_plan_for_step(
    *,
    chief_result: Dict[str, Any],
    step_id: int,
    source_history_path: str | Path | None = None,
    model: str | None = None,
    failure_memory: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    final_pred = chief_result.setdefault("final_pred", {})
    plans = final_pred.get("injection_plans")
    if not isinstance(plans, list):
        plans = []
        final_pred["injection_plans"] = plans
    failure_memory_key = _failure_memory_digest(failure_memory)
    for plan in plans:
        if (
            isinstance(plan, dict)
            and plan.get("step_id") == step_id
            and str(plan.get("failure_memory_digest") or "") == failure_memory_key
        ):
            return {"plan": plan, "generated": False, "raw": ""}
    plans[:] = [
        plan
        for plan in plans
        if not (isinstance(plan, dict) and plan.get("step_id") == step_id)
    ]

    resolved_history_path = Path(
        source_history_path
        or chief_result.get("source_path")
        or ""
    ).resolve()
    if not resolved_history_path.exists():
        raise FileNotFoundError(f"Semantic history not found for Step 6 plan generation: {resolved_history_path}")

    payload = _load_semantic_history(resolved_history_path)
    history_text = _to_chief_history(payload.get("history") or [])

    module = _load_chief_module()
    module.MODEL_NAME = _resolve_model_name(model)
    module.client = module.build_client()

    generated = module.step6_generate_plan_for_candidate(
        history_text=history_text,
        question=str(chief_result.get("question") or payload.get("question") or ""),
        ground_truth=str(chief_result.get("ground_truth") or payload.get("ground_truth") or ""),
        candidate_set=chief_result.get("step5") or {},
        target_step_id=int(step_id),
        raw_history_text=history_text,
        failure_memory=failure_memory,
    )
    plan = generated.get("plan")
    if not isinstance(plan, dict):
        raise RuntimeError(f"Failed to generate Step 6 plan for candidate step {step_id}")
    plan["failure_memory_digest"] = failure_memory_key

    plans.append(plan)
    _sort_cached_plans(chief_result)
    if not isinstance(final_pred.get("selected_primary_step"), int):
        final_pred["selected_primary_step"] = int(step_id)
    if generated.get("raw"):
        history = final_pred.get("on_demand_step6_raw")
        if not isinstance(history, list):
            history = []
            final_pred["on_demand_step6_raw"] = history
        history.append(
            {
                "step_id": int(step_id),
                "raw": str(generated.get("raw") or ""),
            }
        )
    return {"plan": plan, "generated": True, "raw": str(generated.get("raw") or "")}
