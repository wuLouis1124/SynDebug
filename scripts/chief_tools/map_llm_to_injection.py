#!/usr/bin/env python3
"""
Map CHIEF step6 injection plans (LLM-step level) to GAIA replay parameters.

Input artifact requirements
===========================
1) CHIEF result file (--chief_result)
   Supported:
   - summary JSON: {"details": [...]} where each detail has:
       detail["question"]
       detail["final_pred"]["selected_primary_step"]
       detail["final_pred"]["injection_plans"] (list)
   - per-sample JSONL: each line is one detail object with fields above.

   Each injection plan is expected to include:
     - step_id
     - dbg_edit_as_input_text
     - dbg_edit_as_input_json (optional)
     - objective / expected_effect / confidence (optional)

2) LLM-step map file (--llm_step_map)
   JSONL with at least:
     - step_idx
     - runtime_ts_prev
     - runtime_ts_next
   Example source: record/llm/llm_step_map.jsonl

Output artifact format
======================
--out_json (default: ./injection_mapping.json)
{
  "meta": {...},
  "samples": [
    {
      "sample_index": 0,
      "question": "...",
      "selected_primary_step": 14,
      "plans": [
        {
          "plan_index": 0,
          "llm_step_idx": 14,
          "mapped": true,
          "runtime_ts_prev": 40,
          "runtime_ts_next": 41,
          "recommended_cutoff": 40,
          "payload": {"text": "...", "json": {...}},
          "payload_json_path": ".../payloads/sample0_plan0_step14.json",
          "llm_inject_spec_path": ".../payloads/sample0_plan0_step14_llm_inject_spec.json",
          "replay_command_json": "python main.py ... --dbg_edit_as_input @...",
          "replay_command_text": "python main.py ... --dbg_edit_as_input '...'"
        }
      ]
    }
  ]
}

Also writes --out_jsonl (one mapped plan per line) and payload json files.

All generated payloads are automatically anchored to the original question to
avoid replay task drift.
"""

from __future__ import annotations

import argparse
import json
import shlex
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _parse_step_idx(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        try:
            return int(value)
        except Exception:
            return None
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if text.startswith("step"):
        text = text[4:]
    if text.isdigit():
        return int(text)
    return None


def _load_chief_samples(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = _load_jsonl(path)
        return rows
    if suffix == ".json":
        obj = _load_json(path)
        if isinstance(obj, dict) and isinstance(obj.get("details"), list):
            return [x for x in obj["details"] if isinstance(x, dict)]
        if isinstance(obj, dict):
            return [obj]
    raise ValueError(f"Unsupported CHIEF result format: {path}")


def _load_step_map(path: Path) -> dict[int, dict[str, Any]]:
    mapping: dict[int, dict[str, Any]] = {}
    for row in _load_jsonl(path):
        step_idx = _parse_step_idx(row.get("step_idx"))
        if step_idx is None:
            continue
        # Keep last occurrence if duplicates exist.
        mapping[step_idx] = row
    return mapping


def _original_task_anchor(question: str) -> str:
    q_text = str(question or "").strip()
    if not q_text:
        q_text = "(question missing)"
    return (
        "ORIGINAL_TASK_GUARD: Continue solving the original GAIA question below; do not switch tasks.\n"
        f"Original question: {q_text}\n"
        "Guidance follows:"
    )


def _ensure_anchor_text(text: str, question: str) -> str:
    payload_text = str(text or "").strip()
    if not payload_text:
        return _original_task_anchor(question)
    if "ORIGINAL_TASK_GUARD" in payload_text or "Original question:" in payload_text:
        return payload_text
    return f"{_original_task_anchor(question)}\n{payload_text}"


def _safe_payload_json(plan: dict[str, Any], question: str) -> dict[str, Any]:
    payload = plan.get("dbg_edit_as_input_json")
    if not isinstance(payload, dict):
        payload = {}
    content = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        content = str(plan.get("dbg_edit_as_input_text", "")).strip()
    content = _ensure_anchor_text(content, question)
    source = payload.get("source")
    if not isinstance(source, str) or not source.strip():
        source = "user"
    return {"content": content, "source": source}


def _build_replay_command(
    main_py: Path,
    record_dir: Path | None,
    cutoff: int | None,
    payload_json_path: Path | None,
    payload_text: str,
    llm_inject_spec_path: Path | None = None,
) -> tuple[str, str]:
    base = [str(main_py), "--dbg_mode", "replay"]
    if record_dir is not None:
        base.extend(["--dbg_record_dir", str(record_dir)])
    if cutoff is not None:
        base.extend(["--dbg_cutoff", str(cutoff)])
    if llm_inject_spec_path is not None:
        base.extend(["--dbg_llm_inject_spec", f"@{llm_inject_spec_path}"])

    cmd_json = base.copy()
    if payload_json_path is not None:
        cmd_json.extend(["--dbg_edit_as_input", f"@{payload_json_path}"])
    cmd_text = base.copy()
    cmd_text.extend(["--dbg_edit_as_input", payload_text])

    cmd_json_text = "python " + " ".join(shlex.quote(x) for x in cmd_json)
    cmd_text_text = "python " + " ".join(shlex.quote(x) for x in cmd_text)
    return cmd_json_text, cmd_text_text


def build_mapping(
    chief_result: Path,
    llm_step_map: Path,
    out_json: Path,
    out_jsonl: Path,
    payload_dir: Path,
    record_dir: Path | None,
    main_py: Path,
) -> dict[str, Any]:
    samples = _load_chief_samples(chief_result)
    step_map = _load_step_map(llm_step_map)
    payload_dir.mkdir(parents=True, exist_ok=True)

    mapped_samples: list[dict[str, Any]] = []
    mapped_rows: list[dict[str, Any]] = []

    for sample_index, sample in enumerate(samples):
        question = str(sample.get("question", "") or "")
        final_pred = sample.get("final_pred", {})
        if not isinstance(final_pred, dict):
            final_pred = {}
        plans = final_pred.get("injection_plans", [])
        if not isinstance(plans, list):
            plans = []

        selected_primary_step = _parse_step_idx(final_pred.get("selected_primary_step"))
        mapped_plans: list[dict[str, Any]] = []

        for plan_index, plan in enumerate(plans):
            if not isinstance(plan, dict):
                continue
            llm_step_idx = _parse_step_idx(plan.get("step_id"))
            map_row = step_map.get(llm_step_idx) if llm_step_idx is not None else None
            runtime_ts_prev = map_row.get("runtime_ts_prev") if map_row else None
            runtime_ts_next = map_row.get("runtime_ts_next") if map_row else None
            if isinstance(runtime_ts_prev, float):
                runtime_ts_prev = int(runtime_ts_prev)
            if isinstance(runtime_ts_next, float):
                runtime_ts_next = int(runtime_ts_next)
            recommended_cutoff = runtime_ts_prev if isinstance(runtime_ts_prev, int) else runtime_ts_next

            payload_text = _ensure_anchor_text(str(plan.get("dbg_edit_as_input_text", "")).strip(), question)
            payload_json = _safe_payload_json(plan, question)
            payload_path = payload_dir / f"sample{sample_index}_plan{plan_index}_step{llm_step_idx or 'unknown'}.json"
            with payload_path.open("w", encoding="utf-8") as f:
                json.dump(payload_json, f, ensure_ascii=False, indent=2)

            replace_input_text = str(plan.get("replace_input_text", "") or "").strip()
            if not replace_input_text:
                replace_input_text = payload_text
            replace_input_text = _ensure_anchor_text(replace_input_text, question)
            llm_inject_spec = {
                "inject_step_local": 1,
                "replace_input_text": replace_input_text,
                "target_llm_step_global": llm_step_idx,
                "target_runtime_ts_prev": runtime_ts_prev,
                "target_runtime_ts_next": runtime_ts_next,
                "question": question,
            }
            llm_inject_spec_path = (
                payload_dir / f"sample{sample_index}_plan{plan_index}_step{llm_step_idx or 'unknown'}_llm_inject_spec.json"
            )
            with llm_inject_spec_path.open("w", encoding="utf-8") as f:
                json.dump(llm_inject_spec, f, ensure_ascii=False, indent=2)

            replay_cmd_json, replay_cmd_text = _build_replay_command(
                main_py=main_py,
                record_dir=record_dir,
                cutoff=recommended_cutoff if isinstance(recommended_cutoff, int) else None,
                payload_json_path=payload_path,
                payload_text=payload_text,
                llm_inject_spec_path=llm_inject_spec_path,
            )

            mapped = {
                "sample_index": sample_index,
                "plan_index": plan_index,
                "llm_step_idx": llm_step_idx,
                "mapped": map_row is not None,
                "runtime_ts_prev": runtime_ts_prev,
                "runtime_ts_next": runtime_ts_next,
                "recommended_cutoff": recommended_cutoff,
                "agent_in_step": plan.get("agent_in_step", []),
                "objective": plan.get("objective", ""),
                "expected_effect": plan.get("expected_effect", ""),
                "confidence": plan.get("confidence"),
                "payload": {
                    "text": payload_text,
                    "json": payload_json,
                },
                "payload_json_path": str(payload_path),
                "llm_inject_spec_path": str(llm_inject_spec_path),
                "replay_command_json": replay_cmd_json,
                "replay_command_text": replay_cmd_text,
            }
            mapped_plans.append(mapped)
            mapped_rows.append(mapped)

        mapped_samples.append(
            {
                "sample_index": sample_index,
                "question": sample.get("question", ""),
                "source_path": sample.get("source_path", ""),
                "selected_primary_step": selected_primary_step,
                "plans": mapped_plans,
            }
        )

    output = {
        "meta": {
            "created_at": _utc_now(),
            "chief_result": str(chief_result),
            "llm_step_map": str(llm_step_map),
            "record_dir": str(record_dir) if record_dir else None,
            "main_py": str(main_py),
            "num_samples": len(mapped_samples),
            "num_plans": sum(len(s["plans"]) for s in mapped_samples),
        },
        "samples": mapped_samples,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in mapped_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Map CHIEF step6 plans to GAIA replay injection parameters.")
    parser.add_argument("--chief_result", required=True, help="Path to CHIEF summary .json or per-sample .jsonl.")
    parser.add_argument("--llm_step_map", required=True, help="Path to llm_step_map.jsonl.")
    parser.add_argument(
        "--record_dir",
        default=None,
        help="Optional path to record dir used by GAIA replay (--dbg_record_dir).",
    )
    parser.add_argument(
        "--main_py",
        default="main.py",
        help="Path to GAIA main.py used in generated replay command templates.",
    )
    parser.add_argument(
        "--out_json",
        default="injection_mapping.json",
        help="Output mapping json path.",
    )
    parser.add_argument(
        "--out_jsonl",
        default="injection_mapping.jsonl",
        help="Output mapping jsonl path (one plan per line).",
    )
    parser.add_argument(
        "--payload_dir",
        default="payloads",
        help="Directory to store generated payload json files for @path injection.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chief_result = Path(args.chief_result).expanduser().resolve()
    llm_step_map = Path(args.llm_step_map).expanduser().resolve()
    record_dir = Path(args.record_dir).expanduser().resolve() if args.record_dir else None
    main_py = Path(args.main_py).expanduser()
    out_json = Path(args.out_json).expanduser()
    out_jsonl = Path(args.out_jsonl).expanduser()
    payload_dir = Path(args.payload_dir).expanduser()

    output = build_mapping(
        chief_result=chief_result,
        llm_step_map=llm_step_map,
        out_json=out_json,
        out_jsonl=out_jsonl,
        payload_dir=payload_dir,
        record_dir=record_dir,
        main_py=main_py,
    )

    print(f"Mapped samples: {output['meta']['num_samples']}")
    print(f"Mapped plans:   {output['meta']['num_plans']}")
    print(f"Output JSON:    {out_json}")
    print(f"Output JSONL:   {out_jsonl}")
    print(f"Payload dir:    {payload_dir}")


if __name__ == "__main__":
    main()
