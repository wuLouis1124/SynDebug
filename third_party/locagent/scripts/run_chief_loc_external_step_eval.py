#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

LOC_ROOT = Path(__file__).resolve().parents[1]
if str(LOC_ROOT) not in sys.path:
    sys.path.insert(0, str(LOC_ROOT))

from chief_loc.dataset import load_instance_ids_json, select_rows
from chief_loc.path_utils import relativize_payload, to_project_relative_str


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(relativize_payload(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(relativize_payload(payload), ensure_ascii=False) + "\n")


def _empty_usage() -> dict[str, Any]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost($)": 0.0,
    }


def _normalize_usage(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return _empty_usage()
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


def _merge_usage(*items: Any) -> dict[str, Any]:
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    cost = 0.0
    for item in items:
        usage = _normalize_usage(item)
        prompt_tokens += int(usage["prompt_tokens"])
        completion_tokens += int(usage["completion_tokens"])
        total_tokens += int(usage["total_tokens"])
        cost += float(usage["cost($)"])
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost($)": round(cost, 5),
    }


def _normalize_step_id(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        match = re.fullmatch(r"step(\d+)", text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
        if re.fullmatch(r"-?\d+", text):
            return int(text)
    if isinstance(value, dict):
        for key in ("step_id", "chief_step_id", "step", "candidate_step_id"):
            step_id = _normalize_step_id(value.get(key))
            if isinstance(step_id, int):
                return step_id
    return None


def _normalize_entry(raw: Any, *, fallback_instance_id: str | None = None) -> dict[str, Any]:
    if isinstance(raw, int):
        if not fallback_instance_id:
            raise ValueError("Integer entry requires a parent instance_id key")
        return {"instance_id": fallback_instance_id, "step_id": raw}
    if isinstance(raw, dict):
        instance_id = (
            str(raw.get("instance_id") or raw.get("run_label") or raw.get("sample_id") or fallback_instance_id or "").strip()
        )
        step_id = _normalize_step_id(raw)
        if not instance_id or step_id is None:
            raise ValueError(f"Invalid external step entry: {raw}")
        return {
            "instance_id": instance_id,
            "step_id": step_id,
            "raw": raw,
        }
    if isinstance(raw, str):
        step_id = _normalize_step_id(raw)
        if fallback_instance_id and step_id is not None:
            return {"instance_id": fallback_instance_id, "step_id": step_id}
    raise ValueError(f"Unsupported external step entry: {raw}")


def load_external_steps(path: str | Path) -> list[dict[str, Any]]:
    payload = _read_json(path)
    entries: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("samples"), list):
            for item in payload["samples"]:
                entries.append(_normalize_entry(item))
        elif isinstance(payload.get("entries"), list):
            for item in payload["entries"]:
                entries.append(_normalize_entry(item))
        else:
            for key, value in payload.items():
                if key in {"baseline_name", "metadata", "meta"}:
                    continue
                entries.append(_normalize_entry(value, fallback_instance_id=str(key)))
    elif isinstance(payload, list):
        for item in payload:
            entries.append(_normalize_entry(item))
    else:
        raise ValueError(f"Unsupported steps-json root: {type(payload).__name__}")

    deduped: dict[str, dict[str, Any]] = {}
    for item in entries:
        deduped[str(item["instance_id"])] = item
    return [deduped[key] for key in sorted(deduped.keys())]


def _build_context_window(history: list[dict[str, Any]], target_step_id: int, window: int = 2) -> list[dict[str, Any]]:
    index = None
    for idx, row in enumerate(history):
        if not isinstance(row, dict):
            continue
        if _normalize_step_id(row.get("step")) == target_step_id:
            index = idx
            break
    if index is None:
        return []
    start = max(0, index - window)
    end = min(len(history) - 1, index + window)
    out: list[dict[str, Any]] = []
    for idx in range(start, end + 1):
        row = history[idx]
        out.append(
            {
                "step": row.get("step"),
                "role": row.get("role"),
                "message": row.get("message"),
                "content": str(row.get("content") or "")[:1500],
                "is_target": idx == index,
            }
        )
    return out


def _resolve_oracle_model(model: str | None = None) -> str:
    resolved = (
        model
        or os.getenv("LOC_EXTERNAL_STEP_EVAL_MODEL")
        or os.getenv("CHIEF_STEP6_MODEL")
        or os.getenv("CHIEF_MODEL")
        or os.getenv("OPENAI_MODEL")
    )
    if not resolved or not str(resolved).strip():
        raise RuntimeError("Missing model for LocAgent external step evaluation")
    return str(resolved).strip()


def _build_oracle_prompt(
    *,
    instance_id: str,
    question: str,
    ground_truth: str,
    target_step_id: int,
    target_message: int,
    target_content: str,
    context_window: list[dict[str, Any]],
) -> str:
    _ = ground_truth
    return (
        "You are generating one precise oracle user injection for LocAgent replay.\n"
        "Replay semantics:\n"
        "- The old suffix will be truncated before the failed assistant step.\n"
        "- One new user message will be inserted.\n"
        "- LocAgent will rerun from that point.\n\n"
        f"Instance: {instance_id}\n"
        f"Problem:\n{question}\n\n"
        f"Target failed step: {target_step_id}\n"
        f"Target raw message index: {target_message}\n\n"
        "Target step content:\n"
        f"{target_content}\n\n"
        "Local context window:\n"
        f"{json.dumps(context_window, ensure_ascii=False, indent=2)}\n\n"
        "Return strict JSON only:\n"
        "{\n"
        '  "replacement_text": "one concrete user message to insert before this failed step",\n'
        '  "expected_effect": "short description of what this should change"\n'
        "}\n\n"
        "Rules:\n"
        "- Do not mention oracle, replacement, injection, or ground truth.\n"
        "- Give concrete next localization guidance.\n"
        "- The text should read naturally as a new user instruction."
    )


def _build_plan_from_step(
    *,
    replacement_text: str,
    expected_effect: str,
    step_id: int,
    message: int,
) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "message": message,
        "objective": f"External oracle intervention for step {step_id}",
        "replace_input_text": replacement_text,
        "dbg_edit_as_input_text": replacement_text,
        "dbg_edit_as_input_json": {"role": "user", "content": replacement_text},
        "expected_effect": expected_effect,
        "confidence": 1.0,
        "candidate_type": ["external_step_eval"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LocAgent replay using externally selected step ids.")
    parser.add_argument("--steps-json", required=True)
    parser.add_argument("--record-root", required=True)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--model", default=None, help="Oracle generation model")
    parser.add_argument("--replay-model", default=None)
    parser.add_argument("--success-gate-metric", default="entity_hit_at_1")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--max-attempt-num", type=int, default=1)
    parser.add_argument("--instance-id", action="append", default=None)
    parser.add_argument("--instance-list-json", default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from chief_loc.chief_static import build_client, call_llm_json
    from chief_loc.eval import retarget_eval_result
    from chief_loc.replay import ReplayConfig, replay_instance

    record_root = Path(args.record_root).resolve()
    if not record_root.exists():
        raise FileNotFoundError(f"Missing record root: {record_root}")
    output_root = (
        Path(args.output_root).resolve()
        if args.output_root
        else (record_root / "external_step_eval").resolve()
    )
    output_root.mkdir(parents=True, exist_ok=True)

    rows = load_external_steps(args.steps_json)
    selected_instance_ids = list(args.instance_id or [])
    if args.instance_list_json:
        selected_instance_ids.extend(load_instance_ids_json(args.instance_list_json))
    selected = select_rows(
        rows,
        instance_ids=selected_instance_ids,
        start_index=args.start_index,
        end_index=args.end_index,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )

    model_name = _resolve_oracle_model(args.model)
    client = build_client()
    summary_jsonl = output_root / "external_step_eval_summary.jsonl"
    summary_json = output_root / "external_step_eval_summary.json"

    batch_rows: list[dict[str, Any]] = []
    for row in selected:
        instance_id = str(row.get("instance_id"))
        step_id = _normalize_step_id(row.get("step_id"))
        result_row: dict[str, Any] = {
            "instance_id": instance_id,
            "external_step_id": step_id,
        }
        try:
            if step_id is None:
                raise ValueError("Missing external step id")
            record_dir = record_root / instance_id / "record"
            if not record_dir.exists():
                raise FileNotFoundError(f"Missing record dir: {record_dir}")

            record_result = _read_json(record_dir / "record_result.json")
            record_eval = _read_json(record_dir / "locagent_eval.json")
            record_eval = retarget_eval_result(record_eval, success_gate_metric=args.success_gate_metric)
            if bool(record_eval.get("success_gate")):
                result_row.update(
                    {
                        "status": "baseline_success_skip",
                        "baseline_success": True,
                        "replay_success": True,
                        "success_gate_metric": args.success_gate_metric,
                        "baseline_eval_metrics": record_result.get("eval_metrics") or record_eval,
                    }
                )
                batch_rows.append(result_row)
                _append_jsonl(summary_jsonl, result_row)
                continue

            chief_input = _read_json(record_dir / "chief_compatible_history.json")
            history = chief_input.get("history") if isinstance(chief_input.get("history"), list) else []
            target_row = None
            for item in history:
                if not isinstance(item, dict):
                    continue
                if _normalize_step_id(item.get("step")) == step_id:
                    target_row = item
                    break
            if not isinstance(target_row, dict):
                raise KeyError(f"Step {step_id} not found in chief_compatible_history.json")
            message = target_row.get("message")
            if not isinstance(message, int):
                raise ValueError(f"Step {step_id} does not have a replayable raw message index")

            oracle_resp = call_llm_json(
                llm_client=client,
                model=model_name,
                prompt=_build_oracle_prompt(
                    instance_id=instance_id,
                    question=str(chief_input.get("question") or ""),
                    ground_truth=str(chief_input.get("ground_truth") or ""),
                    target_step_id=step_id,
                    target_message=message,
                    target_content=str(target_row.get("content") or ""),
                    context_window=_build_context_window(history, step_id),
                ),
                temperature=0.0,
            )
            oracle_usage = _normalize_usage(oracle_resp.get("usage"))
            parsed = oracle_resp.get("parsed") if isinstance(oracle_resp.get("parsed"), dict) else {}
            replacement_text = str(parsed.get("replacement_text") or "").strip()
            if not replacement_text:
                replacement_text = (
                    "Re-evaluate the current localization branch. "
                    "Use the strongest concrete entity-level evidence to choose the next search anchor, "
                    "and do not prematurely commit to the current wrong candidate."
                )
            expected_effect = str(parsed.get("expected_effect") or "").strip() or "Redirect LocAgent to a better localization branch."

            sample_root = output_root / instance_id
            static_dir = sample_root / "external_static"
            replay_dir = sample_root / "replay"
            plan = _build_plan_from_step(
                replacement_text=replacement_text,
                expected_effect=expected_effect,
                step_id=step_id,
                message=message,
            )
            candidate_set = {
                "candidate_error_subtasks": [],
                "candidate_error_agents": ["LocAgent"],
                "candidate_error_steps": [
                    {
                        "step_id": step_id,
                        "message": message,
                        "agent_in_step": ["LocAgent"],
                        "candidate_type": ["external_step_eval"],
                        "information": {
                            "input": "",
                            "output": str(target_row.get("content") or "")[:1000],
                        },
                        "confidence": 1.0,
                    }
                ],
            }
            final_pred = {
                "selected_primary_step": step_id,
                "selected_primary_message": message,
                "injection_plans": [plan],
            }
            chief_row = {
                "instance_id": instance_id,
                "question": chief_input.get("question"),
                "ground_truth": chief_input.get("ground_truth"),
                "pred": {
                    "primary_step": step_id,
                    "primary_message": message,
                    "plan_count": 1,
                },
                "usage": oracle_usage,
                "step5": candidate_set,
                "final_pred": final_pred,
                "step6_raw": str(oracle_resp.get("text") or "").strip(),
            }
            _write_json(static_dir / "chief_result_row.json", chief_row)
            _write_json(static_dir / "candidate_set.json", candidate_set)
            _write_json(static_dir / "final_pred.json", final_pred)
            _write_json(
                static_dir / "chief_summary.json",
                {
                    "instance_id": instance_id,
                    "primary_step": step_id,
                    "primary_message": message,
                    "candidate_count": 1,
                    "plan_count": 1,
                    "usage": oracle_usage,
                    "output_dir": to_project_relative_str(static_dir),
                    "static_backend": "external_step_eval",
                },
            )

            replay_result = replay_instance(
                record_dir,
                ReplayConfig(
                    output_root=str(record_root),
                    round_name="external_step_eval",
                    static_dir=str(static_dir),
                    replay_output_dir=str(replay_dir),
                    model=args.replay_model or model_name,
                    timeout=args.timeout,
                    max_attempt_num=args.max_attempt_num,
                    success_gate_metric=args.success_gate_metric,
                    overwrite=bool(args.overwrite),
                ),
            )
            result_row.update(
                {
                    "status": "ok",
                    "baseline_success": False,
                    "replay_success": bool(replay_result.get("replay_success")),
                    "success_gate_metric": args.success_gate_metric,
                    "selected_primary_step": step_id,
                    "selected_primary_message": message,
                    "oracle_usage": oracle_usage,
                    "replay_usage": _normalize_usage(replay_result.get("usage")),
                    "total_usage": _merge_usage(oracle_usage, replay_result.get("usage")),
                    "replay_eval_metrics": replay_result.get("eval_metrics"),
                    "replay_result_file": to_project_relative_str(replay_dir / "replay_result.json"),
                    "external_static_dir": to_project_relative_str(static_dir),
                }
            )
        except Exception as exc:
            result_row.update(
                {
                    "status": "error",
                    "baseline_success": False,
                    "replay_success": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        batch_rows.append(result_row)
        _append_jsonl(summary_jsonl, result_row)

    oracle_usage_total = _merge_usage(*[row.get("oracle_usage") for row in batch_rows])
    replay_usage_total = _merge_usage(*[row.get("replay_usage") for row in batch_rows])
    total_usage = _merge_usage(oracle_usage_total, replay_usage_total)
    summary = {
        "steps_json": to_project_relative_str(Path(args.steps_json).resolve()),
        "record_root": to_project_relative_str(record_root),
        "output_root": to_project_relative_str(output_root),
        "summary_jsonl": to_project_relative_str(summary_jsonl),
        "counts": {
            "total": len(batch_rows),
            "ok": sum(1 for row in batch_rows if row.get("status") == "ok"),
            "baseline_success_skip": sum(1 for row in batch_rows if row.get("status") == "baseline_success_skip"),
            "replay_success": sum(1 for row in batch_rows if bool(row.get("replay_success"))),
            "error": sum(1 for row in batch_rows if row.get("status") == "error"),
        },
        "usage_totals": {
            "oracle_generation": oracle_usage_total,
            "replay": replay_usage_total,
            "overall": total_usage,
        },
        "results": batch_rows,
    }
    summary = relativize_payload(summary)
    _write_json(summary_json, summary)
    print(json.dumps({"summary_path": to_project_relative_str(summary_json), "counts": summary["counts"], "usage_totals": summary["usage_totals"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
