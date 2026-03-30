from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

BOOTSTRAP_ROOT = Path(__file__).resolve().parents[3]
if str(BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_ROOT))

from syndebug.chief.path_config import ensure_project_sys_paths

ensure_project_sys_paths()

from m1_runtime_debugger.env import configure_warning_filters, load_project_dotenv
from syndebug.chief.chief_adapter import derive_run_artifacts, load_chief_result, run_chief_analysis
from syndebug.chief.chief_dynamic_reranker import (
    apply_dynamic_updates,
    build_dynamic_update_prompt,
    build_initial_state,
    call_dynamic_rerank_model,
    dump_json,
    dynamic_state_to_jsonable,
    load_dynamic_state,
    normalize_dynamic_response,
    resolve_dynamic_model,
    save_dynamic_state,
    select_next_candidate,
)
from syndebug.chief.chief_failure_memory import summarize_failure_memory
from syndebug.chief.gaia_answer_eval import evaluate_history_answer
from syndebug.chief.chief_mapping import map_plan_to_runtime
from syndebug.chief.chief_prompt_builder import build_replay_suggestion
from syndebug.chief.chief_replay_runner import run_static_replay
from syndebug.chief.chief_step6_planner import ensure_step6_plan_for_step
from syndebug.chief.chief_trial_compatible_builder import build_trial_compatible
from syndebug.chief.runtime_history_builder import build_runtime_semantic_log

load_project_dotenv()
configure_warning_filters()


def _load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _ensure_plan_by_step(
    chief_result: Dict[str, Any],
    step_id: int,
    *,
    source_history_path: str | Path,
    model: str | None = None,
    failure_memory: Dict[str, Any] | None = None,
) -> tuple[Dict[str, Any], bool]:
    plans = ((chief_result.get("final_pred") or {}).get("injection_plans") or [])
    if isinstance(plans, list):
        for plan in plans:
            if isinstance(plan, dict) and plan.get("step_id") == step_id:
                return plan, False
    generated = ensure_step6_plan_for_step(
        chief_result=chief_result,
        step_id=int(step_id),
        source_history_path=source_history_path,
        model=model,
        failure_memory=failure_memory,
    )
    plan = generated.get("plan")
    if isinstance(plan, dict) and plan.get("step_id") == step_id:
        return plan, bool(generated.get("generated"))
    raise KeyError(f"No step6 plan found for candidate step {step_id}")


def _replay_succeeded(replay_result: Dict[str, Any]) -> bool:
    return bool(replay_result.get("terminated")) and str(replay_result.get("status") or "") == "ok"


def _truthy_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_judge_model(model: str | None = None) -> str | None:
    resolved = (
        model
        or os.getenv("CHIEF_ANSWER_JUDGE_MODEL")
        or os.getenv("CHIEF_DYNAMIC_RERANK_MODEL")
        or os.getenv("CHIEF_STEP6_MODEL")
        or os.getenv("CHIEF_MODEL")
        or os.getenv("OPENAI_MODEL")
    )
    if not resolved or not str(resolved).strip():
        return None
    return str(resolved).strip()


def _evaluate_replay_result(
    *,
    replay_result: Dict[str, Any],
    run_label: str,
    run_dir: Path,
    judge_model: str | None,
    enable_llm_judge: bool,
) -> Dict[str, Any]:
    history_json = replay_result.get("history_json")
    if not isinstance(history_json, str) or not history_json.strip():
        return {
            "replay_completed": _replay_succeeded(replay_result),
            "final_answer": "",
            "ground_truth": "",
            "answer_correct": False,
            "match_method": "missing_history_json",
            "judge": None,
        }
    evaluation = evaluate_history_answer(
        history_json_path=history_json,
        run_label=run_label,
        run_dir=run_dir,
        judge_model=judge_model,
        enable_llm_judge=enable_llm_judge,
    )
    return {
        "replay_completed": _replay_succeeded(replay_result),
        **evaluation,
    }


def _round_dir(output_root: Path, round_index: int, step_id: int) -> Path:
    return output_root / f"round_{round_index:02d}_step_{step_id}"


def _enrich_existing_round(
    *,
    output_root: Path,
    run_label: str,
    run_dir: Path,
    round_summary: Dict[str, Any],
    judge_model: str | None,
    enable_llm_judge: bool,
) -> Dict[str, Any]:
    enriched = dict(round_summary)
    round_index = int(enriched.get("round_index"))
    step_id = int(enriched.get("selected_step_id"))
    replay_result_path = _round_dir(output_root, round_index, step_id) / "replay_result.json"
    if not replay_result_path.exists():
        enriched.setdefault("replay_completed", False)
        enriched.setdefault("final_answer", "")
        enriched.setdefault("ground_truth", "")
        enriched.setdefault("answer_correct", False)
        return enriched

    replay_result = _load_json(replay_result_path)
    replay_result.update(
        _evaluate_replay_result(
            replay_result=replay_result,
            run_label=run_label,
            run_dir=run_dir,
            judge_model=judge_model,
            enable_llm_judge=enable_llm_judge,
        )
    )
    dump_json(replay_result_path, replay_result)
    enriched["replay_status"] = replay_result.get("status")
    enriched["terminated"] = replay_result.get("terminated")
    enriched["runtime_error"] = replay_result.get("runtime_error")
    enriched["termination_error"] = replay_result.get("termination_error")
    enriched["termination_message"] = replay_result.get("termination_message")
    enriched["replay_completed"] = bool(replay_result.get("replay_completed"))
    enriched["final_answer"] = replay_result.get("final_answer") or ""
    enriched["ground_truth"] = replay_result.get("ground_truth") or ""
    enriched["answer_correct"] = bool(replay_result.get("answer_correct"))
    enriched["match_method"] = replay_result.get("match_method") or ""
    enriched["history_json"] = replay_result.get("history_json") or ""
    enriched["logs_json"] = replay_result.get("logs_json") or ""
    if replay_result.get("judge") is not None:
        enriched["judge"] = replay_result.get("judge")
    return enriched


def _load_or_init_state(
    *,
    output_root: Path,
    run_dir: Path,
    chief_result: Dict[str, Any],
    lambda_weight: float,
    max_rounds: int,
    run_label: str,
    judge_model: str | None,
    enable_llm_judge: bool,
) -> tuple[Any, bool]:
    state_path = output_root / "dynamic_rerank_state.json"
    if not state_path.exists():
        state = build_initial_state(
            run_dir=run_dir,
            chief_result=chief_result,
            lambda_weight=lambda_weight,
            max_rounds=max_rounds,
        )
        return state, False

    state = load_dynamic_state(state_path)
    state.lambda_weight = float(lambda_weight)
    state.max_rounds = int(max_rounds)
    state.attempt_history = [
        _enrich_existing_round(
            output_root=output_root,
            run_label=run_label,
            run_dir=run_dir,
            round_summary=item if isinstance(item, dict) else {},
            judge_model=judge_model,
            enable_llm_judge=enable_llm_judge,
        )
        for item in state.attempt_history
        if isinstance(item, dict)
    ]

    if any(bool(item.get("answer_correct")) for item in state.attempt_history):
        state.solved = True
        state.stop_reason = "answer_correct"
    else:
        state.solved = False
        if any(not candidate.attempted for candidate in state.candidates):
            state.stop_reason = ""
        elif state.round_index >= state.max_rounds:
            state.stop_reason = "max_rounds_reached"
        else:
            state.stop_reason = "candidate_exhausted"
    return state, True


def _load_semantic_payload(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"question": "", "ground_truth": "", "history": []}
    return _load_json(path)


def _candidate_snapshot(state: Dict[str, Any]) -> list[dict[str, Any]]:
    return list(state.get("candidates") or [])


def _remaining_count(state) -> int:
    return sum(1 for candidate in state.candidates if not candidate.attempted)


def _build_round_summary(
    *,
    round_index: int,
    selected_step_id: int,
    round_dir: Path,
    replay_result: Dict[str, Any],
    normalized_update: Dict[str, Any] | None,
) -> Dict[str, Any]:
    summary = {
        "round_index": round_index,
        "selected_step_id": selected_step_id,
        "round_dir": str(round_dir),
        "replay_status": replay_result.get("status"),
        "terminated": replay_result.get("terminated"),
        "replay_completed": replay_result.get("replay_completed"),
        "runtime_error": replay_result.get("runtime_error"),
        "termination_error": replay_result.get("termination_error"),
        "termination_message": replay_result.get("termination_message"),
        "final_answer": replay_result.get("final_answer") or "",
        "ground_truth": replay_result.get("ground_truth") or "",
        "answer_correct": bool(replay_result.get("answer_correct")),
        "match_method": replay_result.get("match_method") or "",
        "history_json": replay_result.get("history_json") or "",
        "logs_json": replay_result.get("logs_json") or "",
    }
    if replay_result.get("judge") is not None:
        summary["judge"] = replay_result.get("judge")
    if normalized_update is not None:
        summary["dynamic_update"] = normalized_update
    return summary


def _build_final_summary(state) -> Dict[str, Any]:
    successful_attempt = next((item for item in state.attempt_history if bool(item.get("answer_correct"))), None)
    replay_completed_any = any(bool(item.get("replay_completed")) for item in state.attempt_history)
    return {
        "solved": state.solved,
        "repair_success": state.solved,
        "replay_completed_any": replay_completed_any,
        "stop_reason": state.stop_reason,
        "rounds_executed": state.round_index,
        "final_answer": (successful_attempt or {}).get("final_answer", ""),
        "ground_truth": (successful_attempt or {}).get("ground_truth", ""),
        "match_method": (successful_attempt or {}).get("match_method", ""),
        "remaining_candidates": _remaining_count(state),
        "final_ranking": sorted(
            [
                {
                    "step_id": candidate.step_id,
                    "origin_score": candidate.origin_score,
                    "current_score": candidate.current_score,
                    "attempted": candidate.attempted,
                    "attempt_rank": candidate.attempt_rank,
                    "last_delta": candidate.last_delta,
                    "update_reason": candidate.update_reason,
                }
                for candidate in state.candidates
            ],
            key=lambda item: (-float(item["current_score"]), int(item["step_id"])),
        ),
        "attempt_history": state.attempt_history,
    }


def _skip_dynamic_update_result(reason: str, remaining_step_ids: list[int]) -> Dict[str, Any]:
    return {
        "replay_valid": 0.0,
        "task_improvement": 0.0,
        "candidate_updates": [
            {
                "step_id": int(step_id),
                "phi": 0.0,
                "rho": 0.0,
                "kappa": 0.0,
                "eta": 0.0,
                "k_term": 0.0,
                "h_term": 0.0,
                "delta": 0.0,
                "reason": reason,
            }
            for step_id in remaining_step_ids
        ],
        "_dynamic_skipped": True,
        "_dynamic_skip_reason": reason,
    }


def _log_stage(run_label: str, stage: str, message: str) -> None:
    print(f"[{run_label}][{stage}] {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SynDebug dynamic reranking with repeated single-candidate replays on a recorded M1 run")
    parser.add_argument("--run-dir", required=True, help="Recorded run directory, e.g. logs/gaia/gaia_l3_i0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--model", default=None, help="Model for restored replay run (defaults to M1_MODEL/OPENAI_MODEL)")
    parser.add_argument("--chief-model", default=None, help="Model passed to CHIEF Step 1-5 analyzer")
    parser.add_argument("--dynamic-model", default=None, help="Optional override for dynamic reranking model; defaults to CHIEF_DYNAMIC_RERANK_MODEL / CHIEF_STEP6_MODEL")
    parser.add_argument("--chief-results-jsonl", default=None, help="Reuse an existing CHIEF results jsonl instead of invoking CHIEF")
    parser.add_argument("--reuse-chief-output", action="store_true", help="Reuse existing CHIEF output under <run-dir>/chief if present")
    parser.add_argument("--output-dir", default=None, help="Directory for dynamic replay outputs; defaults to <run-dir>/chief_dynamic_replay")
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--lambda-weight", type=float, default=0.5)
    parser.add_argument("--judge-model", default=None, help="Optional override for answer-equivalence judge model")
    parser.add_argument("--disable-llm-judge", action="store_true", help="Disable LLM judge fallback for final-answer equivalence")
    args = parser.parse_args()

    artifacts = derive_run_artifacts(args.run_dir)
    run_dir = Path(args.run_dir).resolve()
    run_label = run_dir.name
    output_root = Path(args.output_dir).resolve() if args.output_dir else (run_dir / "chief_dynamic_replay").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    enable_llm_judge = not args.disable_llm_judge and _truthy_env("CHIEF_ENABLE_LLM_JUDGE", True)
    resolved_judge_model = _resolve_judge_model(args.judge_model)
    error_path = output_root / "dynamic_rerank_error.json"
    if error_path.exists():
        error_path.unlink()

    state = None
    fatal_error = None

    try:
        existing_chief_result_path = output_root / "chief_result_row.json"
        existing_config_path = output_root / "dynamic_rerank_config.json"

        if args.chief_results_jsonl:
            _log_stage(run_label, "chief", "reuse existing CHIEF result")
            chief_result_row = load_chief_result(args.chief_results_jsonl)
            chief_jsonl_path = Path(args.chief_results_jsonl).resolve()
            chief_results_dir = chief_jsonl_path.parent
            runtime_history_path = Path(
                chief_result_row.get("source_path")
                or (chief_results_dir / "_inputs" / "runtime_semantic_history.json")
            ).resolve()
        elif args.reuse_chief_output and existing_chief_result_path.exists() and existing_config_path.exists():
            _log_stage(run_label, "chief", "reuse existing CHIEF snapshot")
            chief_result_row = _load_json(existing_chief_result_path)
            config_payload = _load_json(existing_config_path)
            chief_jsonl_path = Path(config_payload.get("chief_results_jsonl") or "")
            chief_results_dir = Path(config_payload.get("chief_results_dir") or output_root)
            runtime_history_path = Path(config_payload.get("runtime_history_path") or "")
        else:
            _log_stage(run_label, "chief", "start CHIEF analysis")
            chief_run = run_chief_analysis(
                artifacts["history_json"],
                model=args.chief_model,
                results_dir=run_dir / "chief",
                out_tag=run_dir.name,
                reuse_existing=args.reuse_chief_output,
            )
            chief_result_row = chief_run["result"]
            chief_jsonl_path = Path(chief_run["result_jsonl"]).resolve()
            chief_results_dir = Path(chief_run["results_dir"]).resolve()
            runtime_history_path = Path(chief_run["runtime_history"]).resolve()
            _log_stage(run_label, "chief", f"done: {chief_jsonl_path.name}")

        state, resumed = _load_or_init_state(
            output_root=output_root,
            run_dir=run_dir,
            chief_result=chief_result_row,
            lambda_weight=args.lambda_weight,
            max_rounds=args.max_rounds,
            run_label=run_label,
            judge_model=resolved_judge_model,
            enable_llm_judge=enable_llm_judge,
        )
        old_history_payload = _load_semantic_payload(runtime_history_path)

        dump_json(output_root / "chief_result_row.json", chief_result_row)
        dump_json(output_root / "dynamic_rerank_config.json", {
            "run_dir": str(run_dir),
            "chief_results_jsonl": str(chief_jsonl_path),
            "chief_results_dir": str(chief_results_dir),
            "runtime_history_path": str(runtime_history_path),
            "dynamic_model": resolve_dynamic_model(args.dynamic_model),
            "judge_model": resolved_judge_model or "",
            "lambda_weight": args.lambda_weight,
            "max_rounds": args.max_rounds,
        })
        save_dynamic_state(output_root / "dynamic_rerank_state.json", state)
        initial_ranking = ", ".join(
            f"{candidate.step_id}:{candidate.current_score:.2f}"
            for candidate in sorted(state.candidates, key=lambda item: (-item.current_score, item.static_order, item.step_id))[:5]
        )
        if resumed:
            _log_stage(run_label, "dynamic", f"resume existing state round_index={state.round_index} remaining={_remaining_count(state)} ranking={initial_ranking}")
        else:
            _log_stage(run_label, "dynamic", f"initialized candidates -> {initial_ranking}")

        while (not state.solved) and state.round_index < state.max_rounds:
            selected = select_next_candidate(state)
            if selected is None:
                state.stop_reason = "candidate_exhausted"
                break

            round_index = state.round_index
            _log_stage(run_label, f"replay#{round_index + 1}", f"select step {selected.step_id} score={selected.current_score:.2f}")
            round_dir = output_root / f"round_{round_index:02d}_step_{selected.step_id}"
            round_dir.mkdir(parents=True, exist_ok=True)

            failure_memory = summarize_failure_memory(
                run_label=run_label,
                run_dir=run_dir,
                baseline_history_json_path=artifacts["history_json"],
                baseline_semantic_payload=old_history_payload,
                output_root=output_root,
                question=str(chief_result_row.get("question") or old_history_payload.get("question") or ""),
                ground_truth=str(chief_result_row.get("ground_truth") or old_history_payload.get("ground_truth") or ""),
            )
            dump_json(round_dir / "failure_memory.json", failure_memory)
            dump_json(output_root / "latest_failure_memory.json", failure_memory)

            chief_plan, plan_generated = _ensure_plan_by_step(
                chief_result_row,
                selected.step_id,
                source_history_path=runtime_history_path,
                model=args.chief_model,
                failure_memory=failure_memory,
            )
            dump_json(round_dir / "chief_plan_input_failure_memory.json", failure_memory)
            if plan_generated:
                dump_json(output_root / "chief_result_row.json", chief_result_row)
                _log_stage(run_label, f"replay#{round_index + 1}", f"generated step6 plan for step {selected.step_id}")
            mapped_plan = map_plan_to_runtime(
                plan=chief_plan,
                llm_step_map_path=artifacts["llm_step_map"],
                history_json_path=artifacts["history_json"],
                runtime_history_path=runtime_history_path,
            )
            trial_compatible = build_trial_compatible(
                chief_result=chief_result_row,
                mapped_plan=mapped_plan,
                history_json_path=artifacts["history_json"],
                plan_index=round_index,
            )
            suggestion = build_replay_suggestion(
                chief_plan=chief_plan,
                trial_compatible=trial_compatible,
                mapped_plan=mapped_plan,
            )

            dump_json(round_dir / "chief_plan.json", chief_plan)
            dump_json(round_dir / "mapped_plan.json", mapped_plan)
            dump_json(round_dir / "trial_compatible.json", trial_compatible)
            dump_json(round_dir / "replay_suggestion.json", suggestion)

            try:
                replay_result = run_static_replay(
                    artifacts=artifacts,
                    suggestion=suggestion,
                    output_dir=round_dir,
                    port=args.port,
                    model=args.model or os.getenv("M1_MODEL") or os.getenv("OPENAI_MODEL"),
                )
            except Exception as exc:
                replay_result = {
                    "status": "launch_error",
                    "terminated": False,
                    "termination_error": None,
                    "termination_message": None,
                    "runtime_error": f"{type(exc).__name__}: {exc}",
                    "edited_timestamp": None,
                    "edited_groupchat_step": None,
                    "output_dir": str(round_dir),
                }
            replay_result.update(
                {
                    "run_dir": str(run_dir),
                    "chief_results_jsonl": str(chief_jsonl_path),
                    "chief_results_dir": str(chief_results_dir),
                    "round_index": round_index,
                    "chief_step_id": selected.step_id,
                    "runtime_timestamp": mapped_plan.get("runtime_timestamp"),
                }
            )
            replay_result.update(
                _evaluate_replay_result(
                    replay_result=replay_result,
                    run_label=run_label,
                    run_dir=run_dir,
                    judge_model=resolved_judge_model,
                    enable_llm_judge=enable_llm_judge,
                )
            )
            dump_json(round_dir / "replay_result.json", replay_result)
            _log_stage(
                run_label,
                f"replay#{round_index + 1}",
                f"result status={replay_result.get('status')} terminated={replay_result.get('terminated')} answer_correct={replay_result.get('answer_correct')}",
            )

            normalized_update = None
            if replay_result.get("answer_correct"):
                state.solved = True
                state.stop_reason = "answer_correct"
                selected.attempted = True
                selected.attempt_rank = round_index
                state.attempt_history.append(_build_round_summary(
                    round_index=round_index,
                    selected_step_id=selected.step_id,
                    round_dir=round_dir,
                    replay_result=replay_result,
                    normalized_update=None,
                ))
                state.round_index += 1
                save_dynamic_state(output_root / "dynamic_rerank_state.json", state)
                _log_stage(run_label, f"replay#{round_index + 1}", "answer matched GT; stop")
                break

            remaining = [candidate for candidate in state.candidates if not candidate.attempted and candidate.step_id != selected.step_id]
            new_semantic_path = round_dir / "replay_runtime_semantic_history.json"
            new_history_payload: Dict[str, Any]
            history_json = replay_result.get("history_json")
            if isinstance(history_json, str) and Path(history_json).exists():
                try:
                    new_history_payload = build_runtime_semantic_log(
                        history_json_path=history_json,
                        output_path=new_semantic_path,
                        ground_truth=str(chief_result_row.get("ground_truth") or ""),
                    )
                except Exception as exc:
                    new_history_payload = {"question": old_history_payload.get("question", ""), "ground_truth": "", "history": []}
                    dump_json(round_dir / "dynamic_update_error.json", {"build_runtime_semantic_log": f"{type(exc).__name__}: {exc}"})
            else:
                new_history_payload = {"question": old_history_payload.get("question", ""), "ground_truth": "", "history": []}
                dump_json(new_semantic_path, new_history_payload)

            new_history_available = bool((new_history_payload.get("history") or []))

            if remaining and replay_result.get("replay_completed") and new_history_available:
                prompt = build_dynamic_update_prompt(
                    chief_result=chief_result_row,
                    old_history_payload=old_history_payload,
                    new_history_payload=new_history_payload,
                    replay_result=replay_result,
                    selected_candidate=selected,
                    selected_plan=chief_plan,
                    remaining_candidates=remaining,
                )
                raw_dynamic = call_dynamic_rerank_model(prompt=prompt, model=args.dynamic_model)
                dump_json(round_dir / "dynamic_update_raw.json", raw_dynamic)
                normalized_update = normalize_dynamic_response(
                    raw_dynamic,
                    remaining_step_ids=[candidate.step_id for candidate in remaining],
                )
                dump_json(round_dir / "dynamic_update_normalized.json", normalized_update)
                apply_dynamic_updates(
                    state=state,
                    selected_step_id=selected.step_id,
                    normalized_result=normalized_update,
                )
                ranking_snapshot = ", ".join(
                    f"{candidate.step_id}:{candidate.current_score:.2f}"
                    for candidate in sorted(
                        [item for item in state.candidates if not item.attempted],
                        key=lambda item: (-item.current_score, item.static_order, item.step_id),
                    )[:5]
                )
                _log_stage(run_label, f"replay#{round_index + 1}", f"updated ranking -> {ranking_snapshot or 'none'}")
            elif remaining:
                skip_reason = (
                    "Replay did not complete; skip dynamic reranking."
                    if not replay_result.get("replay_completed")
                    else "Replay produced no usable semantic history; skip dynamic reranking."
                )
                normalized_update = _skip_dynamic_update_result(
                    skip_reason,
                    [candidate.step_id for candidate in remaining],
                )
                dump_json(round_dir / "dynamic_update_normalized.json", normalized_update)
                apply_dynamic_updates(
                    state=state,
                    selected_step_id=selected.step_id,
                    normalized_result=normalized_update,
                )
                _log_stage(run_label, f"replay#{round_index + 1}", skip_reason)
            else:
                selected.attempted = True
                selected.attempt_rank = round_index
                normalized_update = {"replay_valid": 0, "task_improvement": 0.0, "candidate_updates": []}

            state.attempt_history.append(_build_round_summary(
                round_index=round_index,
                selected_step_id=selected.step_id,
                round_dir=round_dir,
                replay_result=replay_result,
                normalized_update=normalized_update,
            ))
            state.round_index += 1
            save_dynamic_state(output_root / "dynamic_rerank_state.json", state)
    except Exception as exc:
        fatal_error = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        dump_json(error_path, fatal_error)
        _log_stage(run_label, "dynamic", f"fatal error: {type(exc).__name__}: {exc}")
        raise
    finally:
        if state is not None:
            if not state.solved and not state.stop_reason:
                state.stop_reason = "max_rounds_reached" if state.round_index >= state.max_rounds else "candidate_exhausted"
            save_dynamic_state(output_root / "dynamic_rerank_state.json", state)
            summary = _build_final_summary(state)
            if fatal_error is not None:
                summary["fatal_error"] = fatal_error
            elif error_path.exists():
                error_path.unlink()
            dump_json(output_root / "dynamic_rerank_summary.json", summary)
            _log_stage(run_label, "dynamic", f"finished: repair_success={state.solved} stop_reason={state.stop_reason} rounds={state.round_index}")
            print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
