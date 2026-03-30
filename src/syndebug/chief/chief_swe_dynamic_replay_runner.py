from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

BOOTSTRAP_ROOT = Path(__file__).resolve().parents[3]
if str(BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_ROOT))

from syndebug.chief.path_config import ensure_project_sys_paths

ensure_project_sys_paths()

from m1_runtime_debugger.env import configure_warning_filters, load_project_dotenv
from syndebug.chief.chief_dynamic_reranker import (
    apply_dynamic_updates,
    build_dynamic_update_prompt,
    build_initial_state,
    call_dynamic_rerank_model,
    dump_json,
    dynamic_state_to_jsonable,
    normalize_dynamic_response,
    resolve_dynamic_model,
    save_dynamic_state,
    select_next_candidate,
)
from syndebug.chief.chief_prompt_builder import build_replay_suggestion
from syndebug.chief.chief_swe_failure_memory import summarize_swe_failure_memory
from syndebug.chief.chief_swe_step6_planner import ensure_swe_step6_plan_for_step
from syndebug.chief.chief_swe_adapter import (
    default_output_root,
    load_chief_result,
    run_chief_analysis_from_swe_run,
    run_swe_record,
)
from syndebug.chief.chief_swe_mapping import map_plan_to_swe
from syndebug.chief.chief_swe_trial_compatible_builder import build_trial_compatible
from syndebug.chief.swe_replay_adapter import run_swe_static_replay

load_project_dotenv(override=False)
configure_warning_filters()


def _load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _ensure_plan_by_step(
    chief_result: Dict[str, Any],
    step_id: int,
    *,
    mapped_plan: Dict[str, Any],
    trial_compatible: Dict[str, Any],
    output_root: str | Path,
    model: str | None = None,
    failure_memory: Dict[str, Any] | None = None,
    record_result: Dict[str, Any] | None = None,
) -> tuple[Dict[str, Any], bool, Dict[str, Any]]:
    plans = ((chief_result.get("final_pred") or {}).get("injection_plans") or [])
    if isinstance(plans, list):
        for plan in plans:
            if (
                isinstance(plan, dict)
                and plan.get("step_id") == step_id
                and str(plan.get("planner_source") or "") == "swe_local_oracle_v1"
            ):
                return plan, False, {}
    generated = ensure_swe_step6_plan_for_step(
        chief_result=chief_result,
        step_id=int(step_id),
        mapped_plan=mapped_plan,
        trial_compatible=trial_compatible,
        output_root=output_root,
        model=model,
        failure_memory=failure_memory,
        record_result=record_result,
    )
    plan = generated.get("plan")
    if isinstance(plan, dict) and plan.get("step_id") == step_id:
        return plan, bool(generated.get("generated")), generated
    raise KeyError(f"No step6 plan found for candidate step {step_id}")


def _repair_succeeded(replay_result: Dict[str, Any]) -> bool:
    return bool(replay_result.get("resolved_success"))


def _load_semantic_payload(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"question": "", "ground_truth": "", "history": []}
    return _load_json(path)


def _remaining_count(state) -> int:
    return sum(1 for candidate in state.candidates if not candidate.attempted)


def _build_round_summary(*, round_index: int, selected_step_id: int, replay_result: Dict[str, Any], normalized_update: Dict[str, Any] | None) -> Dict[str, Any]:
    summary = {
        "round_index": round_index,
        "selected_step_id": selected_step_id,
        "replay_status": replay_result.get("status"),
        "runtime_resolved": replay_result.get("resolved"),
        "patch_generated": replay_result.get("patch_generated"),
        "patch_evaluated": replay_result.get("patch_evaluated"),
        "resolved_success": replay_result.get("resolved_success"),
        "evaluation_status": replay_result.get("evaluation_status"),
        "failure": replay_result.get("failure"),
        "failure_reason": replay_result.get("failure_reason"),
        "exception": replay_result.get("exception"),
    }
    if normalized_update is not None:
        summary["dynamic_update"] = normalized_update
    return summary


def _log_stage(run_label: str, stage: str, message: str) -> None:
    print(f"[{run_label}][{stage}] {message}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SWE-bench SynDebug dynamic reranking")
    parser.add_argument("--run-id", required=True, help="SWE replay-lab run id under runs/<run-id>")
    parser.add_argument("--instance-id", default=None, help="SWE-bench instance id; required when record artifacts do not exist")
    parser.add_argument("--max-instances", type=int, default=5)
    parser.add_argument("--sweagent-args", default=None, help="Quoted argument string passed through to sweagent_replay_lab record")
    parser.add_argument("--chief-model", default=None, help="Model passed to CHIEF Step 1-5 analyzer")
    parser.add_argument("--dynamic-model", default=None, help="Optional override for dynamic reranking model")
    parser.add_argument("--chief-results-jsonl", default=None, help="Reuse an existing SWE CHIEF results jsonl")
    parser.add_argument("--reuse-record", action="store_true", help="Reuse existing SWE record artifacts if present")
    parser.add_argument("--reuse-chief-output", action="store_true", help="Reuse existing CHIEF output if present")
    parser.add_argument("--results-root", default=None, help="Override SWE results root; defaults to logs/swe*/<run-id>")
    parser.add_argument("--output-dir", default=None, help="Dynamic replay output dir; defaults to <results-root>/chief_dynamic_replay")
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--lambda-weight", type=float, default=0.5)
    args = parser.parse_args()

    results_root = Path(args.results_root).resolve() if args.results_root else default_output_root(args.run_id)
    run_label = args.run_id
    output_root = Path(args.output_dir).resolve() if args.output_dir else (results_root / "chief_dynamic_replay").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    record_result_path = output_root / "record_result.json"
    record_result_payload = _load_json(record_result_path) if record_result_path.exists() else {}

    if args.chief_results_jsonl:
        _log_stage(run_label, "chief", "reuse existing CHIEF result")
        chief_jsonl_path = Path(args.chief_results_jsonl).resolve()
        chief_run = {
            "result_jsonl": chief_jsonl_path,
            "results_dir": chief_jsonl_path.parent,
            "result": load_chief_result(chief_jsonl_path),
            "runtime_history": chief_jsonl_path.parent / "_inputs" / "swe_semantic_history.json",
            "alignment_path": chief_jsonl_path.parent / "_inputs" / "swe_step_alignment.json",
            "reused": True,
        }
    else:
        if args.instance_id:
            _log_stage(run_label, "record", "start SWE record")
            record_result = run_swe_record(
                run_id=args.run_id,
                instance_id=args.instance_id,
                max_instances=args.max_instances,
                sweagent_args=args.sweagent_args,
                reuse_existing=args.reuse_record,
            )
            record_result_payload = record_result
            dump_json(output_root / "record_result.json", record_result)
            _log_stage(
                run_label,
                "record",
                f"done patch_generated={bool(record_result.get('patch_generated'))} "
                f"patch_evaluated={bool(record_result.get('patch_evaluated'))} "
                f"resolved_success={bool(record_result.get('resolved_success'))}",
            )
            if bool(record_result.get("resolved_success")):
                _log_stage(run_label, "record", "patch resolved by official evaluation; skip CHIEF+replay")
                final_summary = {
                    "run_id": args.run_id,
                    "instance_id": args.instance_id,
                    "solved": True,
                    "resolved_success": True,
                    "replay_completed_any": False,
                    "rounds_executed": 0,
                    "remaining_candidates": None,
                    "stop_reason": "record_patch_resolved",
                    "attempt_history": [],
                    "patch_generated": bool(record_result.get("patch_generated")),
                    "patch_evaluated": bool(record_result.get("patch_evaluated")),
                    "evaluation_status": record_result.get("evaluation_status"),
                    "record_result": record_result,
                }
                dump_json(output_root / "dynamic_rerank_summary.json", final_summary)
                dump_json(
                    output_root / "dynamic_rerank_state.json",
                    {
                        "run_dir": str(results_root),
                        "lambda_weight": float(args.lambda_weight),
                        "max_rounds": int(args.max_rounds),
                        "round_index": 0,
                        "solved": True,
                        "stop_reason": "record_patch_resolved",
                        "candidates": [],
                        "attempt_history": [],
                    },
                )
                print(json.dumps(final_summary, ensure_ascii=False, indent=2))
                return
        _log_stage(run_label, "chief", "start CHIEF analysis")
        chief_run = run_chief_analysis_from_swe_run(
            run_id=args.run_id,
            model=args.chief_model,
            results_dir=results_root / "chief",
            out_tag=args.run_id,
            reuse_existing=args.reuse_chief_output,
        )
        _log_stage(run_label, "chief", f"done: {Path(chief_run['result_jsonl']).name}")

    chief_result_row = chief_run["result"]
    chief_jsonl_path = Path(chief_run["result_jsonl"]).resolve()
    chief_results_dir = Path(chief_run["results_dir"]).resolve()
    semantic_history_path = Path(chief_run["runtime_history"]).resolve()
    alignment_path = Path(chief_run["alignment_path"]).resolve()

    state = build_initial_state(
        run_dir=results_root,
        chief_result=chief_result_row,
        lambda_weight=args.lambda_weight,
        max_rounds=args.max_rounds,
    )
    old_history_payload = _load_semantic_payload(semantic_history_path)

    dump_json(output_root / "chief_result_row.json", chief_result_row)
    dump_json(
        output_root / "dynamic_rerank_config.json",
        {
            "run_id": args.run_id,
            "instance_id": args.instance_id,
            "chief_results_jsonl": str(chief_jsonl_path),
            "chief_results_dir": str(chief_results_dir),
            "semantic_history_path": str(semantic_history_path),
            "alignment_path": str(alignment_path),
            "dynamic_model": resolve_dynamic_model(args.dynamic_model),
            "lambda_weight": args.lambda_weight,
            "max_rounds": args.max_rounds,
        },
    )
    save_dynamic_state(output_root / "dynamic_rerank_state.json", state)
    initial_ranking = ", ".join(
        f"{candidate.step_id}:{candidate.current_score:.2f}"
        for candidate in sorted(state.candidates, key=lambda item: (-item.current_score, item.static_order, item.step_id))[:5]
    )
    _log_stage(run_label, "dynamic", f"initialized candidates -> {initial_ranking}")

    while state.round_index < state.max_rounds:
        selected = select_next_candidate(state)
        if selected is None:
            state.stop_reason = "candidate_exhausted"
            break

        round_index = state.round_index
        _log_stage(run_label, f"replay#{round_index + 1}", f"select step {selected.step_id} score={selected.current_score:.2f}")
        round_dir = output_root / f"round_{round_index:02d}_step_{selected.step_id}"
        round_dir.mkdir(parents=True, exist_ok=True)

        failure_memory = summarize_swe_failure_memory(
            baseline_semantic_payload=old_history_payload,
            record_result=record_result_payload,
            output_root=output_root,
            question=str(chief_result_row.get("question") or old_history_payload.get("question") or ""),
        )
        dump_json(round_dir / "failure_memory.json", failure_memory)
        dump_json(output_root / "latest_failure_memory.json", failure_memory)

        mapped_plan = map_plan_to_swe(
            plan={"step_id": selected.step_id},
            alignment_path=alignment_path,
            semantic_history_path=semantic_history_path,
        )
        trial_compatible = build_trial_compatible(
            chief_result=chief_result_row,
            mapped_plan=mapped_plan,
            semantic_history_path=semantic_history_path,
            plan_index=round_index,
        )

        chief_plan, plan_generated, plan_generation = _ensure_plan_by_step(
            chief_result_row,
            selected.step_id,
            mapped_plan=mapped_plan,
            trial_compatible=trial_compatible,
            output_root=output_root,
            model=args.chief_model,
            failure_memory=failure_memory,
            record_result=record_result_payload,
        )
        if plan_generated:
            dump_json(output_root / "chief_result_row.json", chief_result_row)
            _log_stage(run_label, f"replay#{round_index + 1}", f"generated step6 plan for step {selected.step_id}")
        if isinstance(plan_generation, dict) and plan_generation.get("context"):
            dump_json(round_dir / "chief_plan_context.json", plan_generation.get("context"))
        if isinstance(plan_generation, dict) and plan_generation.get("response") is not None:
            dump_json(round_dir / "chief_plan_generation_response.json", plan_generation.get("response"))
        prompt_text = str((plan_generation or {}).get("prompt") or "").strip()
        if prompt_text:
            (round_dir / "chief_plan_prompt.txt").write_text(prompt_text, encoding="utf-8")

        mapped_plan = map_plan_to_swe(
            plan=chief_plan,
            alignment_path=alignment_path,
            semantic_history_path=semantic_history_path,
        )
        trial_compatible = build_trial_compatible(
            chief_result=chief_result_row,
            mapped_plan=mapped_plan,
            semantic_history_path=semantic_history_path,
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
            replay_result = run_swe_static_replay(
                run_id=args.run_id,
                suggestion=suggestion,
                output_dir=round_dir,
            )
        except Exception as exc:
            replay_result = {
                "status": "launch_error",
                "resolved": False,
                "failure": None,
                "failure_reason": None,
                "exception": f"{type(exc).__name__}: {exc}",
                "output_dir": str(round_dir),
                "semantic_history_path": str(round_dir / "replay_semantic_history.json"),
                "alignment_path": str(round_dir / "replay_step_alignment.json"),
            }
        replay_result.update(
            {
                "run_id": args.run_id,
                "chief_results_jsonl": str(chief_jsonl_path),
                "chief_results_dir": str(chief_results_dir),
                "round_index": round_index,
                "chief_step_id": selected.step_id,
                "inject_step": mapped_plan.get("inject_step"),
            }
        )
        dump_json(round_dir / "replay_result.json", replay_result)
        _log_stage(
            run_label,
            f"replay#{round_index + 1}",
            (
                "result "
                f"status={replay_result.get('status')} "
                f"patch_generated={replay_result.get('patch_generated')} "
                f"resolved_success={replay_result.get('resolved_success')}"
            ),
        )

        normalized_update = None
        if _repair_succeeded(replay_result):
            state.solved = True
            state.stop_reason = "patch_resolved"
            selected.attempted = True
            selected.attempt_rank = round_index
            state.attempt_history.append(
                _build_round_summary(
                    round_index=round_index,
                    selected_step_id=selected.step_id,
                    replay_result=replay_result,
                    normalized_update=None,
                )
            )
            state.round_index += 1
            save_dynamic_state(output_root / "dynamic_rerank_state.json", state)
            _log_stage(run_label, f"replay#{round_index + 1}", "patch resolved; stop")
            break

        remaining = [candidate for candidate in state.candidates if not candidate.attempted and candidate.step_id != selected.step_id]
        new_history_payload = _load_semantic_payload(replay_result.get("semantic_history_path"))
        if not new_history_payload.get("history"):
            new_history_payload = {"question": old_history_payload.get("question", ""), "ground_truth": "", "history": []}

        if remaining:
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
        else:
            selected.attempted = True
            selected.attempt_rank = round_index
            normalized_update = {"replay_valid": 1.0, "task_improvement": 0.0, "candidate_updates": []}

        state.attempt_history.append(
            _build_round_summary(
                round_index=round_index,
                selected_step_id=selected.step_id,
                replay_result=replay_result,
                normalized_update=normalized_update,
            )
        )
        state.round_index += 1
        save_dynamic_state(output_root / "dynamic_rerank_state.json", state)

    if not state.solved and not state.stop_reason:
        state.stop_reason = "max_rounds_reached" if state.round_index >= state.max_rounds else "candidate_exhausted"
    save_dynamic_state(output_root / "dynamic_rerank_state.json", state)

    summary = {
        "solved": state.solved,
        "resolved_success": state.solved,
        "stop_reason": state.stop_reason,
        "rounds_executed": state.round_index,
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
    dump_json(output_root / "dynamic_rerank_summary.json", summary)
    _log_stage(run_label, "dynamic", f"finished: solved={state.solved} stop_reason={state.stop_reason} rounds={state.round_index}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
