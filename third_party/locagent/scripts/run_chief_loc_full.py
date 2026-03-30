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

from chief_loc.dataset import load_benchmark_rows, select_rows
from chief_loc.path_utils import relativize_payload


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(relativize_payload(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(relativize_payload(payload), ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LocAgent record + dynamic pipeline end-to-end.")
    parser.add_argument("--dataset-name", default=None, help="HF dataset name, e.g. czlll/Loc-Bench_V1")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-root", default="logs/chief_loc")
    parser.add_argument("--model", required=True, help="Default model for record/chief/replay/dynamic when specific values are omitted")
    parser.add_argument("--record-model", default=None)
    parser.add_argument("--chief-model", default=None)
    parser.add_argument("--replay-model", default=None)
    parser.add_argument("--dynamic-model", default=None)
    parser.add_argument("--static-backend", default="chief", choices=["chief"])
    parser.add_argument("--instance-id", action="append", default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=1)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--max-attempt-num", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--replay-timeout", type=int, default=900)
    parser.add_argument("--replay-max-attempt-num", type=int, default=1)
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--lambda-weight", type=float, default=0.5)
    parser.add_argument("--use-function-calling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--simple-desc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-example", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ranking-method", default="mrr", choices=["mrr", "majority"])
    parser.add_argument("--eval-k", type=int, default=5)
    parser.add_argument("--success-gate-metric", default="entity_hit_at_1")
    parser.add_argument("--round-name", default="round_00")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compact-max-steps", type=int, default=60)
    parser.add_argument("--compact-max-content-chars", type=int, default=1800)
    parser.add_argument("--compact-max-total-chars", type=int, default=120000)
    parser.add_argument("--disable-compaction", action="store_true")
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
    from chief_loc.dynamic import DynamicConfig, run_dynamic_pipeline
    from chief_loc.record import RecordConfig, record_instance
    from chief_loc.summary import write_result_summary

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
    selected = select_rows(
        rows,
        instance_ids=args.instance_id,
        start_index=args.start_index,
        end_index=args.end_index,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )

    started_at = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_jsonl = output_root / f"pipeline_batch_summary_{started_at}.jsonl"
    summary_json = output_root / f"pipeline_batch_summary_{started_at}.json"
    manifest_path = output_root / f"pipeline_manifest_{started_at}.json"

    manifest = {
        "dataset_name": args.dataset_name,
        "data_path": str(Path(effective_data_path)) if effective_data_path else None,
        "split": args.split,
        "output_root": str(Path(args.output_root)),
        "static_backend": args.static_backend,
        "record_model": args.record_model or args.model,
        "chief_model": args.chief_model or args.model,
        "replay_model": args.replay_model or args.model,
        "dynamic_model": args.dynamic_model or args.model,
        "success_gate_metric": args.success_gate_metric,
        "start_index": args.start_index,
        "end_index": args.end_index,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "selected_count": len(selected),
        "selected_instance_ids": [row.get("instance_id") for row in selected],
    }
    _write_json(manifest_path, manifest)

    compact_cfg = {
        "disable": bool(args.disable_compaction),
        "max_steps": int(args.compact_max_steps),
        "max_content_chars": int(args.compact_max_content_chars),
        "max_total_chars": int(args.compact_max_total_chars),
    }
    record_cfg = RecordConfig(
        model=args.record_model or args.model,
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
    dynamic_cfg = DynamicConfig(
        round_name=args.round_name,
        max_rounds=args.max_rounds,
        static_backend=args.static_backend,
        chief_model=args.chief_model or args.model,
        replay_model=args.replay_model or args.model,
        dynamic_model=args.dynamic_model or args.model,
        success_gate_metric=args.success_gate_metric,
        lambda_weight=args.lambda_weight,
        replay_timeout=args.replay_timeout,
        replay_max_attempt_num=args.replay_max_attempt_num,
        overwrite=bool(args.overwrite),
        compact_cfg=compact_cfg,
        console_log_mode=args.console_log_mode,
    )

    batch_results: list[dict[str, Any]] = []
    counts = {
        "total": 0,
        "record_error": 0,
        "dynamic_error": 0,
        "baseline_success": 0,
        "final_success": 0,
        "final_fail": 0,
    }
    for index, row in enumerate(selected, start=1):
        instance_id = str(row.get("instance_id"))
        sample_payload: dict[str, Any] = {"instance_id": instance_id}
        if should_log_pipeline(args.console_log_mode):
            console_logger.info("[chief-loc-full][%s/%s][%s] record start", index, len(selected), instance_id)
        try:
            record_result = record_instance(row, record_cfg)
            sample_payload["record"] = record_result
        except Exception as exc:
            sample_payload["record"] = {
                "instance_id": instance_id,
                "status": "error",
                "baseline_success": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            sample_payload["dynamic"] = {
                "instance_id": instance_id,
                "status": "skipped_due_to_record_error",
                "final_success": False,
            }
            batch_results.append(sample_payload)
            counts["total"] += 1
            counts["record_error"] += 1
            counts["final_fail"] += 1
            _append_jsonl(summary_jsonl, sample_payload)
            console_logger.error("[chief-loc-full][%s/%s][%s] record error", index, len(selected), instance_id)
            continue

        if bool((sample_payload["record"] or {}).get("baseline_success")):
            counts["baseline_success"] += 1

        if should_log_pipeline(args.console_log_mode):
            console_logger.info("[chief-loc-full][%s/%s][%s] dynamic start", index, len(selected), instance_id)
        try:
            dynamic_result = run_dynamic_pipeline(output_root / instance_id / "record", dynamic_cfg)
            sample_payload["dynamic"] = dynamic_result
        except Exception as exc:
            sample_payload["dynamic"] = {
                "instance_id": instance_id,
                "status": "error",
                "final_success": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            counts["dynamic_error"] += 1

        counts["total"] += 1
        if bool((sample_payload.get("dynamic") or {}).get("final_success")):
            counts["final_success"] += 1
        else:
            counts["final_fail"] += 1

        batch_results.append(sample_payload)
        _append_jsonl(summary_jsonl, sample_payload)
        if should_log_pipeline(args.console_log_mode):
            console_logger.info(
                "[chief-loc-full][%s/%s][%s] done baseline_success=%s final_success=%s",
                index,
                len(selected),
                instance_id,
                (sample_payload.get("record") or {}).get("baseline_success"),
                (sample_payload.get("dynamic") or {}).get("final_success"),
            )

    result_summary_path = write_result_summary(
        output_root,
        static_backend=args.static_backend,
        instance_ids=[str(row.get("instance_id")) for row in selected],
        output_path=output_root / (
            f"locagent_result_summary_{started_at}.json"
            if args.static_backend == "chief"
            else f"locagent_result_summary_{args.static_backend}_{started_at}.json"
        ),
    )

    summary = {
        "manifest_file": str(manifest_path),
        "summary_jsonl": str(summary_jsonl),
        "result_summary_file": str(result_summary_path),
        "summary_file": str(summary_json),
        "counts": counts,
        "results": batch_results,
    }
    summary = relativize_payload(summary)
    _write_json(summary_json, summary)
    emit_short_summary(console_logger, title="chief-loc-full", summary=summary)


if __name__ == "__main__":
    main()
