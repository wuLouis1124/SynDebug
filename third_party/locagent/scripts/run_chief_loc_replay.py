#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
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


def _list_record_rows(record_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for child in sorted(record_root.iterdir()):
        if not child.is_dir():
            continue
        record_dir = child / "record"
        if record_dir.exists():
            rows.append({"instance_id": child.name})
    return rows


def _load_selection_rows(record_root: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.data_path or args.dataset_name:
        return load_benchmark_rows(
            dataset_name=args.dataset_name,
            split=args.split,
            data_path=args.data_path,
        )

    if (
        args.instance_id
        or args.start_index is not None
        or args.end_index is not None
        or args.num_shards > 1
    ):
        manifest_paths = sorted(record_root.glob("record_manifest_*.json"))
        if manifest_paths:
            try:
                manifest = json.loads(manifest_paths[-1].read_text(encoding="utf-8"))
                manifest_data_path = manifest.get("data_path")
                manifest_dataset = manifest.get("dataset_name")
                manifest_split = str(manifest.get("split") or args.split)
                if manifest_data_path or manifest_dataset:
                    return load_benchmark_rows(
                        dataset_name=manifest_dataset,
                        split=manifest_split,
                        data_path=manifest_data_path,
                    )
            except Exception:
                pass

    return _list_record_rows(record_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-round LocAgent replay using CHIEF static outputs.")
    parser.add_argument("--record-root", required=True, help="Root directory produced by run_chief_loc_record.py")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--instance-id", action="append", default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=1)
    parser.add_argument("--model", default=None)
    parser.add_argument("--success-gate-metric", default="entity_hit_at_1")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--max-attempt-num", type=int, default=1)
    parser.add_argument("--round-name", default="round_00")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--console-log-mode", default="pipeline", choices=["quiet", "pipeline", "round"])
    return parser.parse_args()


def _summary_run_tag(args: argparse.Namespace) -> str:
    if args.start_index is not None or args.end_index is not None:
        start = "none" if args.start_index is None else str(args.start_index)
        end = "none" if args.end_index is None else str(args.end_index)
        return f"range_{start}_{end}"
    if args.num_shards > 1:
        return f"shard_{args.shard_index}_of_{args.num_shards}"
    return args.round_name


def main() -> None:
    args = parse_args()
    from chief_loc.console import (
        configure_console_logging,
        emit_short_summary,
        should_log_pipeline,
    )
    from chief_loc.replay import ReplayConfig, replay_instance

    record_root = Path(args.record_root).resolve()
    if not record_root.exists():
        raise FileNotFoundError(f"Missing record root: {record_root}")
    console_logger = configure_console_logging(
        mode=args.console_log_mode,
        log_level=args.log_level,
        output_root=record_root,
    )

    rows = _load_selection_rows(record_root, args)
    selected = select_rows(
        rows,
        instance_ids=args.instance_id,
        start_index=args.start_index,
        end_index=args.end_index,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )

    run_tag = _summary_run_tag(args)
    summary_jsonl = record_root / f"replay_batch_summary_{run_tag}.jsonl"
    summary_json = record_root / f"replay_batch_summary_{run_tag}.json"

    cfg = ReplayConfig(
        output_root=str(record_root),
        round_name=args.round_name,
        model=args.model,
        success_gate_metric=args.success_gate_metric,
        timeout=args.timeout,
        max_attempt_num=args.max_attempt_num,
        overwrite=bool(args.overwrite),
    )

    batch_results: list[dict[str, Any]] = []
    counts = {"total": 0, "replay_success": 0, "replay_fail": 0, "empty_output": 0, "error": 0}
    for index, row in enumerate(selected, start=1):
        instance_id = str(row.get("instance_id"))
        record_dir = record_root / instance_id / "record"
        if should_log_pipeline(args.console_log_mode):
            console_logger.info("[chief-loc-replay][%s/%s][%s] start", index, len(selected), instance_id)
        try:
            result = replay_instance(record_dir, cfg)
        except Exception as exc:
            result = {
                "instance_id": instance_id,
                "status": "error",
                "replay_success": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        batch_results.append(result)
        counts["total"] += 1
        if result.get("status") == "error":
            counts["error"] += 1
        elif result.get("status") == "empty_output":
            counts["empty_output"] += 1
            counts["replay_fail"] += 1
        elif result.get("replay_success") is True:
            counts["replay_success"] += 1
        else:
            counts["replay_fail"] += 1
        _append_jsonl(summary_jsonl, result)
        if should_log_pipeline(args.console_log_mode):
            console_logger.info(
                "[chief-loc-replay][%s/%s][%s] done status=%s replay_success=%s",
                index,
                len(selected),
                instance_id,
                result.get("status"),
                result.get("replay_success"),
            )

    usage_rows = [r.get("usage", {}) for r in batch_results if isinstance(r.get("usage"), dict)]
    summary = {
        "record_root": str(record_root),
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
    emit_short_summary(console_logger, title="chief-loc-replay", summary=summary)


if __name__ == "__main__":
    main()
