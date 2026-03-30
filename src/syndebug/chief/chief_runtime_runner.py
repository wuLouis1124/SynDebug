from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

DATASET = "GAIA_RUNTIME_HISTORY"

BOOTSTRAP_ROOT = Path(__file__).resolve().parents[3]
if str(BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_ROOT))

from syndebug.chief.path_config import CHIEF_SCRIPT, ensure_project_sys_paths

ensure_project_sys_paths()

from m1_runtime_debugger.env import load_project_dotenv

load_project_dotenv()


def _timestamp_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _append_trace(path: str | Path, message: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{_timestamp_utc()} {message}\n")


def _write_json(path: str | Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_chief_module():
    spec = importlib.util.spec_from_file_location("chief_runtime_module", CHIEF_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load CHIEF module from {CHIEF_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_runtime_history(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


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


def _safe_filename_token(text: str, default: str = "item") -> str:
    token = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(text or "").strip())
    token = token.strip("._-")
    return token or default


def _process_runtime_sample(
    module,
    runtime_history_path: Path,
    compact_cfg: Dict[str, Any],
    *,
    trace_log_path: Path | None = None,
) -> Dict[str, Any]:
    def _trace(message: str) -> None:
        if trace_log_path is not None:
            _append_trace(trace_log_path, message)

    data = _load_runtime_history(runtime_history_path)
    raw_history_text = _to_chief_history(data.get("history") or [])
    history_text = raw_history_text
    compact_meta = {
        "enabled": False,
        "original_steps": len(history_text),
        "used_steps": len(history_text),
        "original_total_chars": sum(len(str(x.get("content", ""))) for x in history_text if isinstance(x, dict)),
        "used_total_chars": sum(len(str(x.get("content", ""))) for x in history_text if isinstance(x, dict)),
    }

    if not compact_cfg.get("disable", False):
        history_text, compact_meta = module._compact_history(
            history_text,
            max_steps=int(compact_cfg.get("max_steps", 60)),
            max_content_chars=int(compact_cfg.get("max_content_chars", 1800)),
            max_total_chars=int(compact_cfg.get("max_total_chars", 120000)),
        )
        print(
            f"[Compaction] steps {compact_meta['original_steps']} -> {compact_meta['used_steps']}, "
            f"chars {compact_meta['original_total_chars']} -> {compact_meta['used_total_chars']}"
        )
    _trace(
        "history_loaded "
        f"original_steps={compact_meta['original_steps']} "
        f"used_steps={compact_meta['used_steps']} "
        f"used_chars={compact_meta['used_total_chars']}"
    )

    question = data.get("question", "")
    ground_truth = data.get("ground_truth", "")
    _trace(f"step1_start question_len={len(str(question))} ground_truth_len={len(str(ground_truth))}")
    subtasks, step1_raw = module.step1_generate_subtasks(history_text, question, ground_truth)
    _trace(f"step1_done subtasks={len(subtasks) if isinstance(subtasks, list) else 0}")
    _trace("step2_start")
    edges_dict, step2_raw = module.step2_generate_subtasks_edges(history_text, question, ground_truth, subtasks)
    subtasks_edges = edges_dict.get("subtasks_edges") if isinstance(edges_dict, dict) else None
    _trace(f"step2_done edges={len(subtasks_edges) if isinstance(subtasks_edges, list) else 0}")
    _trace("step3_start")
    subtasks_agents, step3_raw = module.step3_generate_agents(history_text, question, ground_truth, subtasks)
    _trace(f"step3_done subtask_agents={len(subtasks_agents) if isinstance(subtasks_agents, list) else 0}")
    _trace("step4_start")
    all_subtask_edges, step4_raw = module.step4_generate_agents_edges(history_text, question, ground_truth, subtasks_agents)
    _trace(f"step4_done agent_edges={len(all_subtask_edges) if isinstance(all_subtask_edges, list) else 0}")
    dag_graph = module.build_dag_graph(subtasks_agents, edges_dict["subtasks_edges"], all_subtask_edges)
    _trace("step5_start")
    candidate_set, step5_raw = module.step5_predict_candidate_set(history_text, question, ground_truth, dag_graph)
    candidate_steps = candidate_set.get("candidate_error_steps") if isinstance(candidate_set, dict) else None
    _trace(f"step5_done candidates={len(candidate_steps) if isinstance(candidate_steps, list) else 0}")
    _trace("step6_start")
    final_pred = module.step6_predict_final_answer(
        history_text,
        question,
        ground_truth,
        candidate_set,
        dag_graph,
        raw_history_text=raw_history_text,
    )

    selected_primary_step = module.normalize_step(final_pred["final"].get("selected_primary_step"))
    injection_plans = final_pred["final"].get("injection_plans", [])
    if not isinstance(injection_plans, list):
        injection_plans = []
    _trace(
        "step6_done "
        f"selected_primary_step={selected_primary_step} "
        f"plan_count={len(injection_plans)}"
    )

    print("=" * 80)
    print(f"Sample 1: {runtime_history_path.name}")
    print(f"Question: {question}")
    print(f"Primary candidate step: {selected_primary_step}")
    print(f"Injection plans generated: {len(injection_plans)}")

    return {
        "file": str(runtime_history_path),
        "source_path": str(runtime_history_path),
        "question": question,
        "history_compaction": compact_meta,
        "pred": {"primary_step": selected_primary_step, "plan_count": len(injection_plans)},
        "ground_truth": ground_truth,
        "step1_raw": step1_raw,
        "step2_raw": step2_raw,
        "step3_raw": step3_raw,
        "step4_raw": step4_raw,
        "step5_raw": step5_raw,
        "step6_raw": final_pred.get("raw", ""),
        "dag_graph": dag_graph,
        "step5": candidate_set,
        "final_pred": final_pred["final"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime_history", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--disable_compaction", action="store_true")
    parser.add_argument("--max_history_steps", type=int, default=60)
    parser.add_argument("--max_step_content_chars", type=int, default=1800)
    parser.add_argument("--max_history_chars", type=int, default=120000)
    parser.add_argument("--results_root", default="./results/CHIEF")
    parser.add_argument("--out_tag", default=None)
    args = parser.parse_args()

    runtime_history_path = Path(args.runtime_history).resolve()
    if not runtime_history_path.exists():
        raise RuntimeError(f"runtime history file not found: {runtime_history_path}")

    module = _load_chief_module()
    model_name = args.model or os.getenv("OPENAI_MODEL") or os.getenv("MODEL_NAME")
    if not model_name or not str(model_name).strip():
        raise RuntimeError("Missing model for CHIEF runtime runner")

    module.MODEL_NAME = str(model_name).strip()
    module.client = module.build_client()

    start = time.time()
    out_tag = args.out_tag or runtime_history_path.parents[2].name
    results_root = Path(args.results_root)
    sample_results_dir = (results_root / out_tag).resolve()
    sample_results_dir.mkdir(parents=True, exist_ok=True)
    model_token = _safe_filename_token(module.MODEL_NAME, "model")
    per_sample_path = sample_results_dir / f"results_CHIEF_{model_token}_{DATASET}.jsonl"
    with open(per_sample_path, "w", encoding="utf-8") as _:
        pass
    trace_log_path = sample_results_dir / "chief_runtime_trace.log"
    status_path = sample_results_dir / "chief_runtime_status.json"
    error_path = sample_results_dir / "chief_runtime_error.json"
    trace_log_path.write_text("", encoding="utf-8")
    _append_trace(
        trace_log_path,
        f"start runtime_history={runtime_history_path} model={module.MODEL_NAME} dataset={DATASET}",
    )
    _write_json(
        status_path,
        {
            "status": "running",
            "runtime_history": str(runtime_history_path),
            "model": str(module.MODEL_NAME),
            "dataset": DATASET,
            "started_at": _timestamp_utc(),
            "output_jsonl": str(per_sample_path),
        },
    )

    compact_cfg = {
        "disable": bool(args.disable_compaction),
        "max_steps": int(args.max_history_steps),
        "max_content_chars": int(args.max_step_content_chars),
        "max_total_chars": int(args.max_history_chars),
    }

    try:
        result = _process_runtime_sample(
            module,
            runtime_history_path,
            compact_cfg,
            trace_log_path=trace_log_path,
        )
        module.append_jsonl(per_sample_path, result)

        summary = {"mode": "CHIEF", "total": 1, "details": [result]}
        summary_path = sample_results_dir / f"results_CHIEF_{model_token}_{DATASET}_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        _write_json(
            status_path,
            {
                "status": "completed",
                "runtime_history": str(runtime_history_path),
                "model": str(module.MODEL_NAME),
                "dataset": DATASET,
                "started_at": _timestamp_utc(),
                "finished_at": _timestamp_utc(),
                "output_jsonl": str(per_sample_path),
                "summary_json": str(summary_path),
            },
        )
        _append_trace(
            trace_log_path,
            f"completed elapsed_sec={time.time() - start:.2f} output_jsonl={per_sample_path.name}",
        )

        print(f"\nMode: CHIEF")
        print("Num of samples: 1")
        print(f"Output dir: {sample_results_dir}")
        print(f"Output file: {per_sample_path}")
        print(f"Output file: {summary_path}")
        print(f"Time cost: {(time.time() - start) / 60:.2f} min")
    except Exception as exc:
        error_payload = {
            "status": "failed",
            "runtime_history": str(runtime_history_path),
            "model": str(module.MODEL_NAME),
            "dataset": DATASET,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "failed_at": _timestamp_utc(),
            "output_jsonl": str(per_sample_path),
        }
        _write_json(error_path, error_payload)
        _write_json(
            status_path,
            {
                "status": "failed",
                "runtime_history": str(runtime_history_path),
                "model": str(module.MODEL_NAME),
                "dataset": DATASET,
                "error_json": str(error_path),
                "failed_at": _timestamp_utc(),
                "output_jsonl": str(per_sample_path),
            },
        )
        _append_trace(
            trace_log_path,
            f"failed elapsed_sec={time.time() - start:.2f} error={exc}",
        )
        raise


if __name__ == "__main__":
    main()
