from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

DATASET = "SWE_SEMANTIC_HISTORY"

BOOTSTRAP_ROOT = Path(__file__).resolve().parents[3]
if str(BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_ROOT))

from syndebug.chief.path_config import CHIEF_SCRIPT, ensure_project_sys_paths

ensure_project_sys_paths()

from m1_runtime_debugger.env import load_project_dotenv

load_project_dotenv(override=False)


def _load_chief_module():
    spec = importlib.util.spec_from_file_location("chief_swe_runtime_module", CHIEF_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load CHIEF module from {CHIEF_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_runtime_history(path: str | Path) -> Dict[str, Any]:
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


def _safe_filename_token(text: str, default: str = "item") -> str:
    token = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(text or "").strip())
    token = token.strip("._-")
    return token or default


def _process_runtime_sample(module, runtime_history_path: Path, compact_cfg: Dict[str, Any]) -> Dict[str, Any]:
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

    question = data.get("question", "")
    ground_truth = data.get("ground_truth", "")
    subtasks, step1_raw = module.step1_generate_subtasks(history_text, question, ground_truth)
    edges_dict, step2_raw = module.step2_generate_subtasks_edges(history_text, question, ground_truth, subtasks)
    subtasks_agents, step3_raw = module.step3_generate_agents(history_text, question, ground_truth, subtasks)
    all_subtask_edges, step4_raw = module.step4_generate_agents_edges(history_text, question, ground_truth, subtasks_agents)
    dag_graph = module.build_dag_graph(subtasks_agents, edges_dict["subtasks_edges"], all_subtask_edges)
    candidate_set, step5_raw = module.step5_predict_candidate_set(history_text, question, ground_truth, dag_graph)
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
        raise RuntimeError("Missing model for CHIEF SWE runtime runner")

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

    compact_cfg = {
        "disable": bool(args.disable_compaction),
        "max_steps": int(args.max_history_steps),
        "max_content_chars": int(args.max_step_content_chars),
        "max_total_chars": int(args.max_history_chars),
    }

    result = _process_runtime_sample(module, runtime_history_path, compact_cfg)
    module.append_jsonl(per_sample_path, result)

    summary = {"mode": "CHIEF", "total": 1, "details": [result]}
    summary_path = sample_results_dir / f"results_CHIEF_{model_token}_{DATASET}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nMode: CHIEF")
    print("Num of samples: 1")
    print(f"Output dir: {sample_results_dir}")
    print(f"Output file: {per_sample_path}")
    print(f"Output file: {summary_path}")
    print(f"Time cost: {(time.time() - start) / 60:.2f} min")


if __name__ == "__main__":
    main()
