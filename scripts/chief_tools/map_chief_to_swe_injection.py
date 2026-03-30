#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
        return _load_jsonl(path)
    if suffix == ".json":
        obj = _load_json(path)
        if isinstance(obj, dict) and isinstance(obj.get("details"), list):
            return [x for x in obj["details"] if isinstance(x, dict)]
        if isinstance(obj, dict):
            return [obj]
    raise ValueError(f"Unsupported CHIEF result format: {path}")


def _get_plan_text(plan: dict[str, Any], key: str) -> str:
    value = plan.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return ""


def _fallback_replace_input(plan: dict[str, Any]) -> str:
    text = _get_plan_text(plan, "replace_input_text")
    if text:
        return text
    text = _get_plan_text(plan, "dbg_edit_as_input_text")
    if text:
        return text
    dbg_json = plan.get("dbg_edit_as_input_json")
    if isinstance(dbg_json, dict):
        content = dbg_json.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
    return ""


def build_mapping(
    chief_result: Path,
    record_run_id: str,
    out_json: Path,
    out_jsonl: Path,
    payload_dir: Path,
) -> dict[str, Any]:
    samples = _load_chief_samples(chief_result)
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
            rewrite_text = _get_plan_text(plan, "rewrite_history_text")
            replace_input_text = _fallback_replace_input(plan)
            payload = {
                "rewrite_text": rewrite_text,
                "inject_text": replace_input_text,
            }

            payload_path = payload_dir / f"sample{sample_index}_plan{plan_index}_step{llm_step_idx or 'unknown'}.json"
            with payload_path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)

            replay_command = (
                "python -m sweagent_replay_lab replay "
                f"--run_id {record_run_id} "
                f"--inject_step {llm_step_idx if llm_step_idx is not None else '<STEP>'} "
                "--inject_mode rewrite_prev_and_replace_input "
                f"--rewrite_text @<{payload_path}>.rewrite_text "
                f"--inject_text @<{payload_path}>.inject_text"
            )

            mapped = {
                "sample_index": sample_index,
                "plan_index": plan_index,
                "llm_step_idx": llm_step_idx,
                "mapped": llm_step_idx is not None,
                "payload": payload,
                "payload_json_path": str(payload_path.resolve()),
                "objective": str(plan.get("objective", "") or ""),
                "expected_effect": str(plan.get("expected_effect", "") or ""),
                "confidence": plan.get("confidence"),
                "replay_command": replay_command,
            }
            mapped_plans.append(mapped)
            mapped_rows.append(
                {
                    "record_run_id": record_run_id,
                    "question": question,
                    "selected_primary_step": selected_primary_step,
                    **mapped,
                }
            )

        mapped_samples.append(
            {
                "sample_index": sample_index,
                "question": question,
                "selected_primary_step": selected_primary_step,
                "plans": mapped_plans,
            }
        )

    out_obj = {
        "meta": {
            "generated_at": _utc_now(),
            "chief_result": str(chief_result.resolve()),
            "record_run_id": record_run_id,
            "num_samples": len(mapped_samples),
            "num_plans": len(mapped_rows),
        },
        "samples": mapped_samples,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in mapped_rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
    return out_obj


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Map CHIEF step6 plans to SWE replay injection parameters."
    )
    parser.add_argument("--chief_result", required=True, help="CHIEF output json/jsonl path.")
    parser.add_argument("--record_run_id", required=True, help="SWE run_id used in record/replay.")
    parser.add_argument("--out_json", default="./swe_injection_mapping.json", help="Mapping json output path.")
    parser.add_argument("--out_jsonl", default="./swe_injection_mapping.jsonl", help="Mapping jsonl output path.")
    parser.add_argument("--payload_dir", default="./swe_payloads", help="Payload json directory.")
    args = parser.parse_args()

    obj = build_mapping(
        chief_result=Path(args.chief_result).resolve(),
        record_run_id=str(args.record_run_id),
        out_json=Path(args.out_json).resolve(),
        out_jsonl=Path(args.out_jsonl).resolve(),
        payload_dir=Path(args.payload_dir).resolve(),
    )
    print(
        json.dumps(
            {
                "ok": True,
                "out_json": str(Path(args.out_json).resolve()),
                "out_jsonl": str(Path(args.out_jsonl).resolve()),
                "num_samples": obj["meta"]["num_samples"],
                "num_plans": obj["meta"]["num_plans"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
