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
from syndebug.chief.chief_prompt_builder import build_replay_suggestion
from syndebug.chief.chief_swe_adapter import (
    default_output_root,
    load_chief_result,
    run_chief_analysis_from_swe_run,
    run_swe_record,
)
from syndebug.chief.chief_swe_mapping import map_plan_to_swe
from syndebug.chief.chief_swe_step6_planner import ensure_swe_step6_plan_for_step
from syndebug.chief.chief_swe_trial_compatible_builder import build_trial_compatible
from syndebug.chief.swe_replay_adapter import run_swe_static_replay

load_project_dotenv(override=False)
configure_warning_filters()


def _dump_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _select_candidate_step(chief_result: Dict[str, Any], plan_index: int) -> int:
    candidates = ((chief_result.get("step5") or {}).get("candidate_error_steps") or [])
    ranked_steps = [
        int(candidate.get("step_id"))
        for candidate in candidates
        if isinstance(candidate, dict) and isinstance(candidate.get("step_id"), int)
    ]
    if not ranked_steps:
        raise RuntimeError("CHIEF result does not contain step5 candidate_error_steps")
    if plan_index < 0 or plan_index >= len(ranked_steps):
        raise IndexError(f"plan_index out of range: {plan_index}, total_candidates={len(ranked_steps)}")
    return ranked_steps[plan_index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SWE-bench record -> SynDebug -> static replay")
    parser.add_argument("--run-id", required=True, help="SWE replay-lab run id under runs/<run-id>")
    parser.add_argument("--instance-id", default=None, help="SWE-bench instance id; required when record artifacts do not exist")
    parser.add_argument("--max-instances", type=int, default=5)
    parser.add_argument("--sweagent-args", default=None, help="Quoted argument string passed through to sweagent_replay_lab record")
    parser.add_argument("--chief-model", default=None)
    parser.add_argument("--plan-index", type=int, default=0)
    parser.add_argument("--chief-results-jsonl", default=None, help="Reuse an existing SWE CHIEF results jsonl")
    parser.add_argument("--reuse-record", action="store_true", help="Reuse existing SWE record artifacts if present")
    parser.add_argument("--reuse-chief-output", action="store_true", help="Reuse existing CHIEF output if present")
    parser.add_argument("--results-root", default=None, help="Override SWE results root; defaults to logs/swe*/<run-id>")
    parser.add_argument("--output-dir", default=None, help="Replay output dir; defaults to <results-root>/chief_replay/plan_<idx>")
    args = parser.parse_args()

    results_root = Path(args.results_root).resolve() if args.results_root else default_output_root(args.run_id)

    if args.chief_results_jsonl:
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
            record_result = run_swe_record(
                run_id=args.run_id,
                instance_id=args.instance_id,
                max_instances=args.max_instances,
                sweagent_args=args.sweagent_args,
                reuse_existing=args.reuse_record,
            )
            if bool(record_result.get("resolved_success")):
                output_dir = Path(args.output_dir).resolve() if args.output_dir else (results_root / "chief_replay" / f"plan_{args.plan_index}").resolve()
                output_dir.mkdir(parents=True, exist_ok=True)
                replay_result = {
                    "status": "skipped_record_resolved",
                    "resolved": True,
                    "resolved_success": True,
                    "patch_generated": bool(record_result.get("patch_generated")),
                    "patch_evaluated": bool(record_result.get("patch_evaluated")),
                    "evaluation_status": record_result.get("evaluation_status"),
                    "record_result": record_result,
                    "run_id": args.run_id,
                }
                _dump_json(output_dir / "replay_result.json", replay_result)
                print(json.dumps(replay_result, ensure_ascii=False, indent=2))
                return
        chief_run = run_chief_analysis_from_swe_run(
            run_id=args.run_id,
            model=args.chief_model,
            results_dir=results_root / "chief",
            out_tag=args.run_id,
            reuse_existing=args.reuse_chief_output,
        )

    chief_result_row = chief_run["result"]
    semantic_history_path = Path(chief_run["runtime_history"]).resolve()
    alignment_path = Path(chief_run["alignment_path"]).resolve()
    chief_results_dir = Path(chief_run["results_dir"]).resolve()
    chief_jsonl_path = Path(chief_run["result_jsonl"]).resolve()

    target_step_id = _select_candidate_step(chief_result_row, args.plan_index)
    mapped_plan = map_plan_to_swe(
        plan={"step_id": target_step_id},
        alignment_path=alignment_path,
        semantic_history_path=semantic_history_path,
    )
    trial_compatible = build_trial_compatible(
        chief_result=chief_result_row,
        mapped_plan=mapped_plan,
        semantic_history_path=semantic_history_path,
        plan_index=args.plan_index,
    )
    plan_generation = ensure_swe_step6_plan_for_step(
        chief_result=chief_result_row,
        step_id=target_step_id,
        mapped_plan=mapped_plan,
        trial_compatible=trial_compatible,
        failure_memory=None,
        record_result=None,
        output_root=results_root / "chief_replay",
        model=args.chief_model,
    )
    chief_plan = plan_generation["plan"]
    mapped_plan = map_plan_to_swe(
        plan=chief_plan,
        alignment_path=alignment_path,
        semantic_history_path=semantic_history_path,
    )
    trial_compatible = build_trial_compatible(
        chief_result=chief_result_row,
        mapped_plan=mapped_plan,
        semantic_history_path=semantic_history_path,
        plan_index=args.plan_index,
    )
    suggestion = build_replay_suggestion(
        chief_plan=chief_plan,
        trial_compatible=trial_compatible,
        mapped_plan=mapped_plan,
    )

    output_dir = Path(args.output_dir).resolve() if args.output_dir else (results_root / "chief_replay" / f"plan_{args.plan_index}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _dump_json(output_dir / "chief_result_row.json", chief_result_row)
    _dump_json(output_dir / "chief_plan.json", chief_plan)
    _dump_json(output_dir / "mapped_plan.json", mapped_plan)
    _dump_json(output_dir / "trial_compatible.json", trial_compatible)
    _dump_json(output_dir / "replay_suggestion.json", suggestion)
    if plan_generation.get("context"):
        _dump_json(output_dir / "chief_plan_context.json", plan_generation["context"])
    if plan_generation.get("response") is not None:
        _dump_json(output_dir / "chief_plan_generation_response.json", plan_generation["response"])
    prompt_text = str(plan_generation.get("prompt") or "").strip()
    if prompt_text:
        (output_dir / "chief_plan_prompt.txt").write_text(prompt_text, encoding="utf-8")
    _dump_json(
        output_dir / "chief_replay_config.json",
        {
            "run_id": args.run_id,
            "instance_id": args.instance_id,
            "chief_model": args.chief_model,
            "plan_index": args.plan_index,
            "chief_results_jsonl": str(chief_jsonl_path),
            "chief_results_dir": str(chief_results_dir),
            "semantic_history_path": str(semantic_history_path),
            "alignment_path": str(alignment_path),
            "reuse_record": bool(args.reuse_record),
            "reuse_chief_output": bool(args.reuse_chief_output),
            "results_root": str(results_root),
        },
    )

    replay_result = run_swe_static_replay(
        run_id=args.run_id,
        suggestion=suggestion,
        output_dir=output_dir,
    )
    replay_result.update(
        {
            "run_id": args.run_id,
            "chief_results_jsonl": str(chief_jsonl_path),
            "chief_results_dir": str(chief_results_dir),
            "chief_step_id": mapped_plan.get("chief_step_id"),
            "inject_step": mapped_plan.get("inject_step"),
        }
    )
    _dump_json(output_dir / "replay_result.json", replay_result)
    print(json.dumps(replay_result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
