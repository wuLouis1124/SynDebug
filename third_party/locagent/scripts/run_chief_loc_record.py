#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

LOC_ROOT = Path(__file__).resolve().parents[1]
if str(LOC_ROOT) not in sys.path:
    sys.path.insert(0, str(LOC_ROOT))

from chief_loc.dataset import load_benchmark_rows, load_instance_ids_json, select_rows
from chief_loc.path_utils import relativize_payload


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(relativize_payload(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(relativize_payload(payload), ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run chief_loc record+eval pipeline inside LocAgent only.")
    parser.add_argument("--dataset-name", default=None, help="HF dataset name, e.g. czlll/Loc-Bench_V1")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-root", default="logs/chief_loc")
    parser.add_argument("--model", required=True)
    parser.add_argument("--instance-id", action="append", default=None)
    parser.add_argument("--instance-list-json", default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=1)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--max-attempt-num", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--use-function-calling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--simple-desc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-example", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ranking-method", default="mrr", choices=["mrr", "majority"])
    parser.add_argument("--eval-k", type=int, default=5)
    parser.add_argument("--success-gate-metric", default="entity_hit_at_1")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--console-log-mode", default="pipeline", choices=["quiet", "pipeline", "round"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from chief_loc.console import (
        configure_console_logging,
        emit_short_summary,
        should_log_pipeline,
    )
    from chief_loc.record import RecordConfig, record_instance

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    console_logger = configure_console_logging(
        mode=args.console_log_mode,
        log_level=args.log_level,
        output_root=output_root,
    )

    default_local_data = Path("data") / "test-00000-of-00001.parquet"
    effective_data_path = args.data_path
    if effective_data_path is None and args.dataset_name is None and default_local_data.exists():
        effective_data_path = str(default_local_data)

    rows = load_benchmark_rows(
        dataset_name=args.dataset_name,
        split=args.split,
        data_path=effective_data_path,
    )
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

    started_at = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest_path = output_root / f"record_manifest_{started_at}.json"
    summary_jsonl = output_root / f"record_batch_summary_{started_at}.jsonl"
    summary_json = output_root / f"record_batch_summary_{started_at}.json"

    manifest = {
        "dataset_name": args.dataset_name,
        "data_path": str(Path(effective_data_path)) if effective_data_path else None,
        "split": args.split,
        "output_root": str(Path(args.output_root)),
        "model": args.model,
        "num_samples": args.num_samples,
        "max_attempt_num": args.max_attempt_num,
        "timeout": args.timeout,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "instance_list_json": args.instance_list_json,
        "selected_count": len(selected),
        "selected_instance_ids": [row.get("instance_id") for row in selected],
    }
    _write_json(manifest_path, manifest)

    cfg = RecordConfig(
        model=args.model,
        output_root=str(output_root),
        num_samples=args.num_samples,
        max_attempt_num=args.max_attempt_num,
        timeout=args.timeout,
        use_function_calling=bool(args.use_function_calling),
        simple_desc=bool(args.simple_desc),
        use_example=bool(args.use_example),
        ranking_method=args.ranking_method,
        eval_k=args.eval_k,
        success_gate_metric=args.success_gate_metric,
        overwrite=bool(args.overwrite),
    )

    batch_results: list[dict[str, Any]] = []
    counts = {
        "total": 0,
        "baseline_success": 0,
        "baseline_fail": 0,
        "empty_output": 0,
        "error": 0,
    }
    for index, row in enumerate(selected, start=1):
        instance_id = str(row.get("instance_id"))
        if should_log_pipeline(args.console_log_mode):
            console_logger.info("[chief-loc][%s/%s][%s] start", index, len(selected), instance_id)
        try:
            result = record_instance(row, cfg)
        except Exception as exc:
            result = {
                "instance_id": instance_id,
                "status": "error",
                "baseline_success": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        batch_results.append(result)
        counts["total"] += 1
        if result.get("status") == "error":
            counts["error"] += 1
        elif result.get("status") == "empty_output":
            counts["empty_output"] += 1
            counts["baseline_fail"] += 1
        elif result.get("baseline_success") is True:
            counts["baseline_success"] += 1
        else:
            counts["baseline_fail"] += 1
        _append_jsonl(summary_jsonl, result)
        if should_log_pipeline(args.console_log_mode):
            console_logger.info(
                "[chief-loc][%s/%s][%s] done status=%s baseline_success=%s",
                index,
                len(selected),
                instance_id,
                result.get("status"),
                result.get("baseline_success"),
            )

    usage_rows = [r.get("usage", {}) for r in batch_results if isinstance(r.get("usage"), dict)]
    summary = {
        "manifest_file": str(manifest_path),
        "summary_jsonl": str(summary_jsonl),
        "summary_file": str(summary_json),
        "counts": counts,
        "average_prompt_tokens": (
            sum(float(u.get("prompt_tokens", 0) or 0) for u in usage_rows) / len(usage_rows)
            if usage_rows else 0.0
        ),
        "average_completion_tokens": (
            sum(float(u.get("completion_tokens", 0) or 0) for u in usage_rows) / len(usage_rows)
            if usage_rows else 0.0
        ),
        "average_cost": (
            sum(float(u.get("cost($)", 0) or 0) for u in usage_rows) / len(usage_rows)
            if usage_rows else 0.0
        ),
        "results": batch_results,
    }
    summary = relativize_payload(summary)
    _write_json(summary_json, summary)
    emit_short_summary(console_logger, title="chief-loc-record", summary=summary)


if __name__ == "__main__":
    main()
