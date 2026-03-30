from __future__ import annotations

import copy
import json
import logging
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .chief_static import load_chief_history_json, normalize_step
from .path_utils import relativize_payload
from .dynamic_reranker import (
    apply_dynamic_updates,
    build_dynamic_update_prompt,
    build_initial_state,
    call_dynamic_rerank_model,
    dynamic_state_to_jsonable,
    normalize_dynamic_response,
    save_dynamic_state,
    select_next_candidate,
)
from .eval import DEFAULT_SUCCESS_GATE_METRIC, extract_metric_view, retarget_eval_result
from .replay import ReplayConfig, replay_instance
from .static_backend import (
    backend_initial_static_dir_name,
    backend_static_dir_name,
    generate_plan_for_candidate,
    normalize_static_backend,
    run_static_backend_for_record_dir,
)

logger = logging.getLogger("chief_loc.console")


@dataclass
class DynamicConfig:
    round_name: str = "round_00"
    max_rounds: int = 5
    static_backend: str = "chief"
    chief_model: str | None = None
    replay_model: str | None = None
    dynamic_model: str | None = None
    success_gate_metric: str = DEFAULT_SUCCESS_GATE_METRIC
    lambda_weight: float = 0.5
    replay_timeout: int = 900
    replay_max_attempt_num: int = 1
    overwrite: bool = False
    compact_cfg: dict[str, Any] = field(default_factory=dict)
    console_log_mode: str = "pipeline"
    dynamic_root_name: str = "dynamic"
    candidate_source: str = "static_backend"
    initial_selection: str = "ranked"
    random_seed: int = 42
    use_type_guidance: bool = True


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(relativize_payload(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_usage_block(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost($)": 0.0,
        }
    prompt_tokens = int(value.get("prompt_tokens", 0) or 0)
    completion_tokens = int(value.get("completion_tokens", 0) or 0)
    total_tokens = int(value.get("total_tokens", prompt_tokens + completion_tokens) or (prompt_tokens + completion_tokens))
    cost = float(value.get("cost($)", 0.0) or 0.0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost($)": round(cost, 5),
    }


def _is_round_summary_complete(
    round_summary: dict[str, Any] | None,
    *,
    static_backend: str,
    success_gate_metric: str,
    round_paths: dict[str, Path] | None = None,
) -> bool:
    if not isinstance(round_summary, dict):
        return False
    if round_summary.get("success_gate_metric") != success_gate_metric:
        return False
    if normalize_static_backend(round_summary.get("static_backend", "chief")) != static_backend:
        return False
    if str(round_summary.get("status") or "").strip() != "ok":
        return False
    if round_paths is not None:
        if not (round_paths["chief_static_dir"] / "chief_result_row.json").exists():
            return False
        if not (round_paths["replay_dir"] / "replay_result.json").exists():
            return False
    return True


def _is_dynamic_summary_complete(
    summary: dict[str, Any] | None,
    *,
    static_backend: str,
    success_gate_metric: str,
) -> bool:
    if not isinstance(summary, dict):
        return False
    if summary.get("success_gate_metric") != success_gate_metric:
        return False
    if normalize_static_backend((summary.get("config") or {}).get("static_backend", "chief")) != static_backend:
        return False
    status = str(summary.get("status") or "").strip()
    if status == "baseline_success_skip":
        return True
    if status != "ok":
        return False
    stopped_reason = str(summary.get("stopped_reason") or "").strip()
    return stopped_reason in {"replay_success", "candidate_exhausted", "max_rounds_reached", "no_candidate"}


def _merge_usage_blocks(*blocks: Any) -> dict[str, Any]:
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    cost = 0.0
    for block in blocks:
        normalized = _normalize_usage_block(block)
        prompt_tokens += int(normalized["prompt_tokens"])
        completion_tokens += int(normalized["completion_tokens"])
        total_tokens += int(normalized["total_tokens"])
        cost += float(normalized["cost($)"])
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost($)": round(cost, 5),
    }


def _prepare_dynamic_paths(
    sample_dir: Path,
    round_name: str,
    static_backend: str,
    dynamic_root_name: str = "dynamic",
) -> dict[str, Path]:
    backend = normalize_static_backend(static_backend)
    root_name = str(dynamic_root_name or "dynamic").strip() or "dynamic"
    dynamic_root = (sample_dir / root_name).resolve()
    dynamic_dir = (dynamic_root if backend == "chief" else (dynamic_root / backend)).resolve()
    round_dir = (dynamic_dir / round_name).resolve()
    chief_static_dir = (round_dir / backend_static_dir_name(backend)).resolve()
    replay_dir = (round_dir / "replay").resolve()
    dynamic_dir.mkdir(parents=True, exist_ok=True)
    round_dir.mkdir(parents=True, exist_ok=True)
    return {
        "dynamic_dir": dynamic_dir,
        "round_dir": round_dir,
        "chief_static_dir": chief_static_dir,
        "replay_dir": replay_dir,
        "initial_chief_static_dir": dynamic_dir / backend_initial_static_dir_name(backend),
        "round_summary": round_dir / "round_summary.json",
        "dynamic_summary": dynamic_dir / "dynamic_summary.json",
        "latest_failure_memory": dynamic_dir / "latest_failure_memory.json",
        "dynamic_state": dynamic_dir / "dynamic_rerank_state.json",
    }


def _build_all_step_static_result(
    *,
    record_path: Path,
    chief_payload: dict[str, Any],
    instance_id: str,
    initial_selection: str,
    random_seed: int,
) -> dict[str, Any]:
    history = chief_payload.get("history")
    if not isinstance(history, list):
        raise RuntimeError("chief_compatible_history.json does not contain a usable history list")

    candidate_steps: list[dict[str, Any]] = []
    for row in history:
        if not isinstance(row, dict):
            continue
        step_id = normalize_step(row.get("step"))
        message = row.get("message")
        if step_id is None or not isinstance(message, int):
            continue
        role = str(row.get("role") or "").strip() or "LocAgent"
        content = str(row.get("content") or "")
        candidate_steps.append(
            {
                "step_id": step_id,
                "message": message,
                "agent_in_step": [role],
                "candidate_type": ["all_steps_random"],
                "loop_issue": {"is_in_loop": False, "loop_role": "none", "loop_group_id": None},
                "data_issue": {
                    "has_issue": False,
                    "data_item": "",
                    "source_step": max(0, step_id - 1),
                    "consistency_score": 1.0,
                    "explanation": "Synthetic all-step candidate pool used for dynamic-only ablation.",
                },
                "irrecoverability_issue": {
                    "is_irrecoverable": False,
                    "reason": "Synthetic candidate pool does not assume irrecoverability.",
                },
                "impact": {"affected_steps": [], "impact_score": 0.0},
                "information": {"input": "", "output": content[:1200]},
                "confidence": 0.5,
                "original_direction_text": "Synthetic all-step candidate for dynamic-only ablation.",
                "original_input_text": content[:1200],
            }
        )

    if not candidate_steps:
        raise RuntimeError("No replayable steps found in chief_compatible_history.json")

    unique_by_step: dict[int, dict[str, Any]] = {}
    for item in candidate_steps:
        unique_by_step[int(item["step_id"])] = item
    ordered = [unique_by_step[key] for key in sorted(unique_by_step.keys())]
    if str(initial_selection or "ranked").strip().lower() == "random":
        rng = random.Random(int(random_seed))
        rng.shuffle(ordered)

    return {
        "file": str(record_path / "chief_compatible_history.json"),
        "source_path": str(record_path / "chief_compatible_history.json"),
        "instance_id": instance_id,
        "question": str(chief_payload.get("question") or ""),
        "ground_truth": str(chief_payload.get("ground_truth") or ""),
        "dag_graph": {"synthetic": True, "candidate_source": "all_steps"},
        "step5": {
            "candidate_error_subtasks": [],
            "candidate_error_agents": ["LocAgent"],
            "candidate_error_steps": ordered,
        },
        "pred": {
            "primary_step": None,
            "primary_message": None,
            "plan_count": 0,
        },
        "final_pred": {
            "selected_primary_step": None,
            "selected_primary_message": None,
            "injection_plans": [],
        },
        "usage": _normalize_usage_block(None),
        "usage_by_stage": {
            "step1": _normalize_usage_block(None),
            "step2": _normalize_usage_block(None),
            "step3": _normalize_usage_block(None),
            "step4": _normalize_usage_block(None),
            "step5": _normalize_usage_block(None),
            "step6": _normalize_usage_block(None),
        },
        "synthetic_candidate_source": "all_steps",
    }


def _derive_round_name(base_round_name: str, round_index: int) -> str:
    if round_index <= 0:
        return base_round_name
    match = re.match(r"^(.*?)(\d+)$", str(base_round_name))
    if match:
        prefix, raw_num = match.groups()
        width = len(raw_num)
        return f"{prefix}{int(raw_num) + round_index:0{width}d}"
    return f"{base_round_name}_{round_index:02d}"


def _extract_injection_plan(chief_result: dict[str, Any]) -> dict[str, Any] | None:
    final_pred = chief_result.get("final_pred")
    if not isinstance(final_pred, dict):
        return None
    plans = final_pred.get("injection_plans")
    if not isinstance(plans, list) or not plans:
        return None
    return plans[0] if isinstance(plans[0], dict) else None


def _write_round_chief_outputs(output_dir: Path, chief_result: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "chief_result_row.json", chief_result)
    _write_json(output_dir / "dag_graph.json", chief_result.get("dag_graph") or {})
    _write_json(output_dir / "candidate_set.json", chief_result.get("step5") or {})
    _write_json(output_dir / "final_pred.json", chief_result.get("final_pred") or {})
    summary = {
        "instance_id": chief_result.get("instance_id"),
        "source_path": chief_result.get("source_path"),
        "primary_step": (chief_result.get("pred") or {}).get("primary_step"),
        "primary_message": (chief_result.get("pred") or {}).get("primary_message"),
        "plan_count": (chief_result.get("pred") or {}).get("plan_count"),
        "candidate_count": len(((chief_result.get("step5") or {}).get("candidate_error_steps") or [])),
        "usage": _normalize_usage_block(chief_result.get("usage")),
        "output_dir": str(output_dir),
    }
    _write_json(output_dir / "chief_summary.json", summary)


def _build_round_chief_result(
    *,
    base_chief_result: dict[str, Any],
    generated_plan: dict[str, Any],
) -> dict[str, Any]:
    round_result = copy.deepcopy(base_chief_result)
    selected_primary_step = generated_plan.get("selected_primary_step")
    selected_primary_message = generated_plan.get("selected_primary_message")
    plan = generated_plan.get("plan")
    plans = [plan] if isinstance(plan, dict) else []
    round_usage = _normalize_usage_block(generated_plan.get("usage"))
    round_result["pred"] = {
        "primary_step": selected_primary_step,
        "primary_message": selected_primary_message,
        "plan_count": len(plans),
    }
    round_result["step6_raw"] = str(generated_plan.get("raw") or "")
    round_result["usage"] = round_usage
    round_result["usage_by_stage"] = {
        "step6": round_usage,
    }
    round_result["final_pred"] = {
        "selected_primary_step": selected_primary_step,
        "selected_primary_message": selected_primary_message,
        "injection_plans": plans,
    }
    return round_result


def _load_runtime_history(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return _load_json(path)


def _load_or_run_round_chief(
    *,
    round_paths: dict[str, Path],
    base_chief_result: dict[str, Any],
    generated_plan: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    row_path = round_paths["chief_static_dir"] / "chief_result_row.json"
    if row_path.exists() and not overwrite:
        return _load_json(row_path)
    chief_result = _build_round_chief_result(
        base_chief_result=base_chief_result,
        generated_plan=generated_plan,
    )
    _write_round_chief_outputs(round_paths["chief_static_dir"], chief_result)
    return chief_result


def _apply_round_snapshot_to_state(
    *,
    state,
    round_summary: dict[str, Any],
    round_index: int,
) -> None:
    ranking_after = round_summary.get("ranking_after")
    by_step = {candidate.step_id: candidate for candidate in state.candidates}
    if isinstance(ranking_after, list):
        for item in ranking_after:
            if not isinstance(item, dict):
                continue
            step_id = item.get("step_id")
            if not isinstance(step_id, int):
                continue
            candidate = by_step.get(step_id)
            if candidate is None:
                continue
            if isinstance(item.get("message"), int):
                candidate.message = item.get("message")
            try:
                candidate.origin_score = float(item.get("origin_score", candidate.origin_score))
            except Exception:
                pass
            try:
                candidate.current_score = float(item.get("current_score", candidate.current_score))
            except Exception:
                pass
            candidate.attempted = bool(item.get("attempted", candidate.attempted))
            if isinstance(item.get("attempt_rank"), int):
                candidate.attempt_rank = int(item.get("attempt_rank"))
            try:
                candidate.last_delta = float(item.get("last_delta", candidate.last_delta) or 0.0)
            except Exception:
                candidate.last_delta = candidate.last_delta
            candidate.update_reason = str(item.get("update_reason") or candidate.update_reason)
    state.round_index = max(int(state.round_index), int(round_index) + 1)
    if not any(
        isinstance(item, dict) and item.get("round_name") == round_summary.get("round_name")
        for item in state.attempt_history
    ):
        state.attempt_history.append(round_summary)


def _load_record_eval(record_path: Path, success_gate_metric: str) -> dict[str, Any]:
    eval_path = record_path / "locagent_eval.json"
    if not eval_path.exists():
        return {
            "success_gate_metric": success_gate_metric,
            "success_gate": False,
        }
    payload = _load_json(eval_path)
    return retarget_eval_result(payload, success_gate_metric=success_gate_metric)


def _paired_k_metric(success_gate_metric: str) -> str | None:
    metric = str(success_gate_metric or "").strip()
    if metric.endswith("_at_1"):
        return metric[:-5] + "_at_k"
    return None


def _derive_step6_strategy(
    *,
    success_gate_metric: str,
    baseline_eval_metrics: dict[str, Any] | None,
    latest_eval_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    baseline = extract_metric_view(baseline_eval_metrics or {})
    latest = extract_metric_view(latest_eval_metrics or {})
    gate_at_1 = bool(latest.get(success_gate_metric, False))
    gate_at_k_name = _paired_k_metric(success_gate_metric)
    gate_at_k = bool(latest.get(gate_at_k_name, False)) if gate_at_k_name else False

    mode = "ranking_priority"
    reason = (
        f"{success_gate_metric} is still false while {gate_at_k_name} is true, "
        "so prioritize reranking and entity/candidate disambiguation over blind expansion."
        if gate_at_k_name
        else "Success gate remains false; prioritize sharper local ranking."
    )
    negative_constraints = [
        "Do not generate a generic 'investigate more' oracle.",
        "Do not rely on broad workflow coaching or simple anti-finish language.",
    ]
    positive_requirements = [
        "Produce a local oracle that materially changes the next ranking or branch decision.",
    ]

    if gate_at_1:
        mode = "stabilize_success"
        reason = f"{success_gate_metric} is already true; preserve the successful direction and avoid unnecessary expansion."
        negative_constraints.extend(
            [
                "Do not disturb the currently successful localization path.",
                "Do not expand the candidate set without a concrete contradiction.",
            ]
        )
        positive_requirements.extend(
            [
                "Keep the current top-ranked entity/path stable unless direct evidence contradicts it.",
            ]
        )
    elif gate_at_k_name and gate_at_k:
        mode = "ranking_priority"
        negative_constraints.extend(
            [
                "Do not expand the candidate set by default when the target layer is already hit@k.",
                "Do not rank broad relevance, caller proximity, or graph centrality above direct bug-trigger evidence.",
            ]
        )
        positive_requirements.extend(
            [
                f"Treat this as a reranking problem because {gate_at_k_name} is true but {success_gate_metric} is false.",
                "Explicitly compare the strongest existing candidates and justify which one should move to top-1.",
                "Use direct causal responsibility and concrete evidence as the ranking rule.",
            ]
        )
    else:
        mode = "expansion_priority"
        reason = (
            f"{gate_at_k_name} is false while {success_gate_metric} is false, "
            "so prioritize targeted set expansion and branch redirection before fine-grained reranking."
            if gate_at_k_name
            else "Success gate remains false and no hit@k signal is available; prioritize targeted expansion."
        )
        negative_constraints.extend(
            [
                "Do not overfit to the current shortlist when the target layer is not hit@k.",
                "Do not pretend the current candidate pool is sufficient if it lacks the target-layer hit@k signal.",
            ]
        )
        positive_requirements.extend(
            [
                "Expand the working set in a targeted way that is justified by the current failure trace.",
                "Name the missing search direction, evidence type, or repository region that should be brought into the candidate pool.",
            ]
        )

    return {
        "mode": mode,
        "reason": reason,
        "success_gate_metric": success_gate_metric,
        "paired_hit_at_k_metric": gate_at_k_name,
        "baseline_eval_metrics": baseline,
        "latest_eval_metrics": latest,
        "negative_constraints": negative_constraints[:5],
        "positive_requirements": positive_requirements[:5],
    }


def _build_failure_memory(
    round_summaries: list[dict[str, Any]],
    *,
    baseline_eval_metrics: dict[str, Any] | None = None,
    success_gate_metric: str = DEFAULT_SUCCESS_GATE_METRIC,
) -> dict[str, Any]:
    failed_items: list[dict[str, Any]] = []
    for round_summary in round_summaries:
        if not isinstance(round_summary, dict):
            continue
        if bool(round_summary.get("replay_success")):
            continue
        chief_block = round_summary.get("chief") if isinstance(round_summary.get("chief"), dict) else {}
        replay_eval = round_summary.get("replay_eval_metrics") if isinstance(round_summary.get("replay_eval_metrics"), dict) else {}
        failed_items.append(
            {
                "round_name": round_summary.get("round_name"),
                "selected_primary_step": round_summary.get("selected_primary_step"),
                "selected_primary_message": round_summary.get("selected_primary_message"),
                "candidate_count": round_summary.get("candidate_count"),
                "plan_count": round_summary.get("plan_count"),
                "candidate_types": chief_block.get("candidate_types"),
                "injection_plan": chief_block.get("injection_plan"),
                "status": round_summary.get("status"),
                "replay_success": bool(round_summary.get("replay_success")),
                "replay_eval_metrics": extract_metric_view(replay_eval or {}),
                "prediction_preview": replay_eval.get("prediction_preview") if isinstance(replay_eval, dict) else None,
            }
        )

    latest_eval_metrics = failed_items[-1].get("replay_eval_metrics") if failed_items else extract_metric_view(baseline_eval_metrics or {})
    step6_strategy = _derive_step6_strategy(
        success_gate_metric=success_gate_metric,
        baseline_eval_metrics=baseline_eval_metrics,
        latest_eval_metrics=latest_eval_metrics,
    )

    if not failed_items:
        return {
            "has_failure_memory": False,
            "latest_round": None,
            "failed_steps": [],
            "failed_messages": [],
            "items": [],
            "baseline_eval_metrics": extract_metric_view(baseline_eval_metrics or {}),
            "latest_eval_metrics": latest_eval_metrics,
            "step6_strategy": step6_strategy,
            "derived_constraints": {
                "negative_constraints": step6_strategy.get("negative_constraints", []),
                "positive_requirements": step6_strategy.get("positive_requirements", []),
            },
        }

    failed_steps: list[int] = []
    failed_messages: list[int] = []
    for item in failed_items:
        step = item.get("selected_primary_step")
        message = item.get("selected_primary_message")
        if isinstance(step, int) and step not in failed_steps:
            failed_steps.append(step)
        if isinstance(message, int) and message not in failed_messages:
            failed_messages.append(message)

    return {
        "has_failure_memory": True,
        "latest_round": failed_items[-1].get("round_name"),
        "failed_steps": failed_steps,
        "failed_messages": failed_messages,
        "items": failed_items,
        "baseline_eval_metrics": extract_metric_view(baseline_eval_metrics or {}),
        "latest_eval_metrics": latest_eval_metrics,
        "step6_strategy": step6_strategy,
        "derived_constraints": {
            "negative_constraints": step6_strategy.get("negative_constraints", []),
            "positive_requirements": step6_strategy.get("positive_requirements", []),
        },
    }


def run_dynamic_pipeline(record_dir: str | Path, config: DynamicConfig) -> dict[str, Any]:
    record_path = Path(record_dir).resolve()
    if not record_path.exists():
        raise FileNotFoundError(f"Missing record dir: {record_path}")

    sample_dir = record_path.parent
    static_backend = normalize_static_backend(config.static_backend)
    if str(config.candidate_source or "static_backend").strip().lower() == "all_steps" and static_backend != "chief":
        raise ValueError("candidate_source='all_steps' is only supported with static_backend='chief'")
    base_paths = _prepare_dynamic_paths(
        sample_dir,
        config.round_name,
        static_backend,
        config.dynamic_root_name,
    )
    if base_paths["dynamic_summary"].exists() and not config.overwrite:
        try:
            cached_summary = _load_json(base_paths["dynamic_summary"])
        except Exception:
            cached_summary = None
        if _is_dynamic_summary_complete(
            cached_summary,
            static_backend=static_backend,
            success_gate_metric=config.success_gate_metric,
        ):
            return cached_summary

    record_result_path = record_path / "record_result.json"
    if not record_result_path.exists():
        raise FileNotFoundError(f"Missing record result: {record_result_path}")
    record_result = _load_json(record_result_path)
    instance_id = str(record_result.get("instance_id") or sample_dir.name)
    record_eval = _load_record_eval(record_path, config.success_gate_metric)
    baseline_success = bool(record_eval.get("success_gate"))

    if baseline_success:
        round_summary = {
            "instance_id": instance_id,
            "round_name": config.round_name,
            "round_index": None,
            "static_backend": static_backend,
            "status": "baseline_success_skip",
            "baseline_success": True,
            "success_gate_metric": config.success_gate_metric,
            "replay_success": True,
            "selected_primary_step": None,
            "selected_primary_message": None,
            "chief_static_dir": None,
            "replay_dir": None,
            "chief_result_row_file": None,
            "replay_result_file": None,
        }
        dynamic_summary = {
            "instance_id": instance_id,
            "status": "baseline_success_skip",
            "baseline_success": True,
            "final_success": True,
            "success_gate_metric": config.success_gate_metric,
            "baseline_eval_metrics": extract_metric_view(record_eval),
            "stopped_reason": "baseline_success",
            "round_count": 0,
            "rounds": [],
            "config": asdict(config),
        }
        _write_json(base_paths["round_summary"], round_summary)
        _write_json(
            base_paths["latest_failure_memory"],
            _build_failure_memory(
                [],
                baseline_eval_metrics=record_eval,
                success_gate_metric=config.success_gate_metric,
            ),
        )
        _write_json(base_paths["dynamic_summary"], dynamic_summary)
        return dynamic_summary

    chief_input_path = record_path / "chief_compatible_history.json"
    runtime_history_path = record_path / "runtime_semantic_history.json"
    if not chief_input_path.exists():
        raise FileNotFoundError(f"Missing CHIEF input file: {chief_input_path}")
    chief_payload = load_chief_history_json(chief_input_path)
    old_history_payload = _load_runtime_history(runtime_history_path)

    if str(config.candidate_source or "static_backend").strip().lower() == "all_steps":
        initial_chief_result = _build_all_step_static_result(
            record_path=record_path,
            chief_payload=chief_payload,
            instance_id=instance_id,
            initial_selection=config.initial_selection,
            random_seed=config.random_seed,
        )
        _write_round_chief_outputs(base_paths["initial_chief_static_dir"], initial_chief_result)
    else:
        initial_chief_result = run_static_backend_for_record_dir(
            record_path,
            backend=static_backend,
            model=config.chief_model,
            output_dir=base_paths["initial_chief_static_dir"],
            overwrite=config.overwrite,
            compact_cfg=config.compact_cfg or None,
            failure_memory=None,
            success_gate_metric=config.success_gate_metric,
        )
    state = build_initial_state(
        run_dir=base_paths["dynamic_dir"],
        chief_result=initial_chief_result,
        lambda_weight=config.lambda_weight,
        max_rounds=config.max_rounds,
    )
    save_dynamic_state(base_paths["dynamic_state"], state)

    rounds: list[dict[str, Any]] = []
    failure_memory: dict[str, Any] | None = _build_failure_memory(
        rounds,
        baseline_eval_metrics=record_eval,
        success_gate_metric=config.success_gate_metric,
    )
    final_success = False
    stopped_reason = "round_limit_reached"

    for round_index in range(max(1, int(config.max_rounds))):
        round_name = _derive_round_name(config.round_name, round_index)
        round_paths = _prepare_dynamic_paths(
            sample_dir,
            round_name,
            static_backend,
            config.dynamic_root_name,
        )
        if round_paths["round_summary"].exists() and not config.overwrite:
            try:
                round_summary = _load_json(round_paths["round_summary"])
            except Exception:
                round_summary = None
            if _is_round_summary_complete(
                round_summary,
                static_backend=static_backend,
                success_gate_metric=config.success_gate_metric,
                round_paths=round_paths,
            ):
                rounds.append(round_summary)
                _apply_round_snapshot_to_state(
                    state=state,
                    round_summary=round_summary,
                    round_index=round_index,
                )
                save_dynamic_state(base_paths["dynamic_state"], state)
                failure_memory = _build_failure_memory(
                    rounds,
                    baseline_eval_metrics=record_eval,
                    success_gate_metric=config.success_gate_metric,
                )
                _write_json(base_paths["latest_failure_memory"], failure_memory)
                if round_summary.get("replay_success"):
                    final_success = True
                    state.solved = True
                    state.stop_reason = "replay_success"
                    save_dynamic_state(base_paths["dynamic_state"], state)
                    stopped_reason = "replay_success"
                    break
                continue

        selected = select_next_candidate(state)
        if selected is None:
            stopped_reason = "candidate_exhausted"
            break

        if str(config.console_log_mode).strip().lower() == "round":
            logger.info(
                "[chief-loc-round][%s][%s] start step=%s message=%s score=%.4f",
                instance_id,
                round_name,
                selected.step_id,
                selected.message,
                selected.current_score,
            )

        _write_json(round_paths["round_dir"] / "failure_memory_before.json", failure_memory or {})

        generated_plan = generate_plan_for_candidate(
            backend=static_backend,
            static_result=initial_chief_result,
            chief_payload=chief_payload,
            target_step_id=selected.step_id,
            failure_memory=failure_memory,
            model=config.chief_model,
            use_type_guidance=config.use_type_guidance,
        )
        chief_result = _load_or_run_round_chief(
            round_paths=round_paths,
            base_chief_result=initial_chief_result,
            generated_plan=generated_plan,
            overwrite=config.overwrite,
        )

        replay_cfg = ReplayConfig(
            output_root=str(sample_dir),
            round_name=round_name,
            static_dir=str(round_paths["chief_static_dir"]),
            replay_output_dir=str(round_paths["replay_dir"]),
            model=config.replay_model,
            timeout=config.replay_timeout,
            max_attempt_num=config.replay_max_attempt_num,
            success_gate_metric=config.success_gate_metric,
            overwrite=config.overwrite,
        )
        replay_result = replay_instance(record_path, replay_cfg)

        primary_step = (chief_result.get("pred") or {}).get("primary_step")
        primary_message = (chief_result.get("pred") or {}).get("primary_message")
        injection_plan = _extract_injection_plan(chief_result)
        candidate_steps = ((chief_result.get("step5") or {}).get("candidate_error_steps") or [])
        candidate_types = None
        if isinstance(candidate_steps, list):
            for item in candidate_steps:
                if not isinstance(item, dict):
                    continue
                if item.get("step_id") == primary_step and item.get("message") == primary_message:
                    candidate_types = item.get("candidate_type")
                    break

        replay_eval = None
        replay_eval_file = replay_result.get("replay_eval_file")
        if replay_eval_file:
            try:
                replay_eval = _load_json(Path(replay_eval_file))
            except Exception:
                replay_eval = None

        ranking_before = [
            {
                "step_id": candidate.step_id,
                "message": candidate.message,
                "origin_score": candidate.origin_score,
                "current_score": candidate.current_score,
                "attempted": candidate.attempted,
            }
            for candidate in sorted(
                [item for item in state.candidates if not item.attempted],
                key=lambda item: (-item.current_score, item.static_order, item.step_id),
            )
        ]

        dynamic_update = None
        dynamic_update_raw_file = None
        dynamic_update_normalized_file = None
        dynamic_update_usage = _normalize_usage_block(None)
        if replay_result.get("replay_success"):
            selected.attempted = True
            selected.attempt_rank = state.round_index
        else:
            remaining = [
                candidate
                for candidate in state.candidates
                if not candidate.attempted and candidate.step_id != selected.step_id
            ]
            if remaining:
                replay_history_payload = {}
                replay_history_file = replay_result.get("runtime_semantic_history_file")
                if replay_history_file:
                    replay_history_payload = _load_runtime_history(Path(replay_history_file))
                prompt = build_dynamic_update_prompt(
                    chief_result=initial_chief_result,
                    old_history_payload=old_history_payload,
                    new_history_payload=replay_history_payload,
                    replay_result=replay_result,
                    replay_eval=replay_eval,
                    selected_candidate=selected,
                    selected_plan=injection_plan or {},
                    remaining_candidates=remaining,
                )
                raw_dynamic = call_dynamic_rerank_model(prompt=prompt, model=config.dynamic_model)
                dynamic_update_usage = _normalize_usage_block(raw_dynamic.get("usage"))
                dynamic_update_raw_file = str(round_paths["round_dir"] / "dynamic_update_raw.json")
                _write_json(Path(dynamic_update_raw_file), raw_dynamic)
                dynamic_update = normalize_dynamic_response(
                    raw_dynamic,
                    remaining_step_ids=[candidate.step_id for candidate in remaining],
                )
                dynamic_update_normalized_file = str(round_paths["round_dir"] / "dynamic_update_normalized.json")
                _write_json(Path(dynamic_update_normalized_file), dynamic_update)
                apply_dynamic_updates(
                    state=state,
                    selected_step_id=selected.step_id,
                    normalized_result=dynamic_update,
                )
            else:
                selected.attempted = True
                selected.attempt_rank = state.round_index
                dynamic_update = {"replay_valid": 1.0, "task_improvement": 0.0, "candidate_updates": []}

        chief_usage = _normalize_usage_block(chief_result.get("usage"))
        replay_usage = _normalize_usage_block((replay_result or {}).get("usage"))
        round_total_usage = _merge_usage_blocks(chief_usage, dynamic_update_usage, replay_usage)
        ranking_after = [
            {
                "step_id": candidate.step_id,
                "message": candidate.message,
                "origin_score": candidate.origin_score,
                "current_score": candidate.current_score,
                "attempted": candidate.attempted,
                "attempt_rank": candidate.attempt_rank,
                "last_delta": candidate.last_delta,
                "update_reason": candidate.update_reason,
            }
            for candidate in sorted(
                state.candidates,
                key=lambda item: (-item.current_score, item.static_order, item.step_id),
            )
        ]

        round_summary = {
            "instance_id": instance_id,
            "round_name": round_name,
            "round_index": round_index,
            "static_backend": static_backend,
            "candidate_source": config.candidate_source,
            "initial_selection": config.initial_selection,
            "use_type_guidance": bool(config.use_type_guidance),
            "status": "ok" if replay_result.get("status") == "ok" else replay_result.get("status"),
            "baseline_success": False,
            "success_gate_metric": config.success_gate_metric,
            "replay_success": bool(replay_result.get("replay_success")),
            "selected_primary_step": primary_step,
            "selected_primary_message": primary_message,
            "candidate_count": len(candidate_steps) if isinstance(candidate_steps, list) else 0,
            "plan_count": (chief_result.get("pred") or {}).get("plan_count"),
            "chief_static_dir": str(round_paths["chief_static_dir"]),
            "replay_dir": str(round_paths["replay_dir"]),
            "chief_result_row_file": str(round_paths["chief_static_dir"] / "chief_result_row.json"),
            "replay_result_file": str(round_paths["replay_dir"] / "replay_result.json"),
            "dynamic_update_raw_file": dynamic_update_raw_file,
            "dynamic_update_normalized_file": dynamic_update_normalized_file,
            "chief_usage": chief_usage,
            "dynamic_update_usage": dynamic_update_usage,
            "round_total_usage": round_total_usage,
            "chief": {
                "primary_step": primary_step,
                "primary_message": primary_message,
                "plan_count": (chief_result.get("pred") or {}).get("plan_count"),
                "candidate_types": candidate_types,
                "injection_plan": injection_plan,
            },
            "replay": replay_result,
            "replay_eval_metrics": extract_metric_view(replay_eval or {}),
            "dynamic_update": dynamic_update,
            "ranking_before": ranking_before,
            "ranking_after": ranking_after,
        }
        rounds.append(round_summary)
        _write_json(round_paths["round_summary"], round_summary)

        if str(config.console_log_mode).strip().lower() == "round":
            metrics = round_summary.get("replay_eval_metrics") if isinstance(round_summary.get("replay_eval_metrics"), dict) else {}
            logger.info(
                "[chief-loc-round][%s][%s] done success=%s entity@1=%s entity@k=%s module@1=%s module@k=%s file@1=%s file@k=%s",
                instance_id,
                round_name,
                bool(round_summary.get("replay_success")),
                metrics.get("entity_hit_at_1"),
                metrics.get("entity_hit_at_k"),
                metrics.get("module_hit_at_1"),
                metrics.get("module_hit_at_k"),
                metrics.get("file_hit_at_1"),
                metrics.get("file_hit_at_k"),
            )

        state.attempt_history.append(round_summary)
        state.round_index += 1
        save_dynamic_state(base_paths["dynamic_state"], state)

        failure_memory = _build_failure_memory(
            rounds,
            baseline_eval_metrics=record_eval,
            success_gate_metric=config.success_gate_metric,
        )
        _write_json(base_paths["latest_failure_memory"], failure_memory)
        _write_json(round_paths["round_dir"] / "failure_memory_after.json", failure_memory)

        if replay_result.get("replay_success"):
            final_success = True
            state.solved = True
            state.stop_reason = "replay_success"
            save_dynamic_state(base_paths["dynamic_state"], state)
            stopped_reason = "replay_success"
            break

        if primary_step is None and primary_message is None:
            state.stop_reason = "no_candidate"
            save_dynamic_state(base_paths["dynamic_state"], state)
            stopped_reason = "no_candidate"
            break

    if not final_success and not state.stop_reason:
        state.stop_reason = "max_rounds_reached" if state.round_index >= state.max_rounds else "candidate_exhausted"
        save_dynamic_state(base_paths["dynamic_state"], state)
    if state.stop_reason:
        stopped_reason = state.stop_reason

    final_status = rounds[-1]["status"] if rounds else "no_round_executed"
    initial_static_usage = _normalize_usage_block(initial_chief_result.get("usage"))
    replay_usage_total = _merge_usage_blocks(*[(round_item.get("replay") or {}).get("usage") for round_item in rounds])
    round_static_usage_total = _merge_usage_blocks(*[round_item.get("chief_usage") for round_item in rounds])
    rerank_usage_total = _merge_usage_blocks(*[round_item.get("dynamic_update_usage") for round_item in rounds])
    pipeline_usage_total = _merge_usage_blocks(
        initial_static_usage,
        round_static_usage_total,
        rerank_usage_total,
        replay_usage_total,
    )
    dynamic_summary = {
        "instance_id": instance_id,
        "status": final_status,
        "baseline_success": False,
        "final_success": final_success,
        "success_gate_metric": config.success_gate_metric,
        "static_backend": static_backend,
        "candidate_source": config.candidate_source,
        "initial_selection": config.initial_selection,
        "use_type_guidance": bool(config.use_type_guidance),
        "dynamic_root_name": config.dynamic_root_name,
        "baseline_eval_metrics": extract_metric_view(record_eval),
        "stopped_reason": stopped_reason,
        "round_count": len(rounds),
        "rounds": rounds,
        "initial_chief_static_dir": str(base_paths["initial_chief_static_dir"]),
        "dynamic_state_file": str(base_paths["dynamic_state"]),
        "final_ranking": dynamic_state_to_jsonable(state).get("candidates", []),
        "usage": {
            "initial_static": initial_static_usage,
            "round_static": round_static_usage_total,
            "dynamic_rerank": rerank_usage_total,
            "replay": replay_usage_total,
            "total": pipeline_usage_total,
        },
        "config": asdict(config),
    }
    _write_json(base_paths["dynamic_summary"], dynamic_summary)
    return dynamic_summary
