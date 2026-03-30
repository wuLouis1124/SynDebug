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

from chief_loc.dataset import load_benchmark_rows, load_instance_ids_json, select_rows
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
    parser = argparse.ArgumentParser(description="Run multi-round dynamic LocAgent pipeline.")
    parser.add_argument("--record-root", required=True, help="Root directory produced by run_chief_loc_record.py")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--instance-id", action="append", default=None)
    parser.add_argument("--instance-list-json", default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=1)
    parser.add_argument("--chief-model", default=None)
    parser.add_argument("--static-backend", default="chief", choices=["chief"])
    parser.add_argument("--replay-model", default=None)
    parser.add_argument("--dynamic-model", default=None)
    parser.add_argument("--success-gate-metric", default="entity_hit_at_1")
    parser.add_argument("--lambda-weight", type=float, default=0.5)
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--replay-timeout", type=int, default=900)
    parser.add_argument("--replay-max-attempt-num", type=int, default=1)
    parser.add_argument("--round-name", default="round_00")
    parser.add_argument("--dynamic-root-name", default="dynamic")
    parser.add_argument("--candidate-source", default="static_backend", choices=["static_backend", "all_steps"])
    parser.add_argument("--initial-selection", default="ranked", choices=["ranked", "random"])
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--disable-type-guidance", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compact-max-steps", type=int, default=60)
    parser.add_argument("--compact-max-content-chars", type=int, default=1800)
    parser.add_argument("--compact-max-total-chars", type=int, default=120000)
    parser.add_argument("--disable-compaction", action="store_true")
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


def _experiment_suffix(args: argparse.Namespace) -> str:
    token = str(args.dynamic_root_name or "dynamic").strip()
    return "" if token == "dynamic" else f"_{token}"


def main() -> None:
    args = parse_args()
    from chief_loc.console import (
        configure_console_logging,
        emit_short_summary,
        should_log_pipeline,
    )
    from chief_loc.dynamic import DynamicConfig, run_dynamic_pipeline
    from chief_loc.summary import write_result_summary

    record_root = Path(args.record_root).resolve()
    if not record_root.exists():
        raise FileNotFoundError(f"Missing record root: {record_root}")
    console_logger = configure_console_logging(
        mode=args.console_log_mode,
        log_level=args.log_level,
        output_root=record_root,
    )

    rows = _load_selection_rows(record_root, args)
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

    run_tag = _summary_run_tag(args)
    summary_jsonl = record_root / f"dynamic_batch_summary{_experiment_suffix(args)}_{run_tag}.jsonl"
    summary_json = record_root / f"dynamic_batch_summary{_experiment_suffix(args)}_{run_tag}.json"
    if args.static_backend != "chief":
        summary_jsonl = record_root / f"dynamic_batch_summary_{args.static_backend}{_experiment_suffix(args)}_{run_tag}.jsonl"
        summary_json = record_root / f"dynamic_batch_summary_{args.static_backend}{_experiment_suffix(args)}_{run_tag}.json"
    compact_cfg = {
        "disable": bool(args.disable_compaction),
        "max_steps": int(args.compact_max_steps),
        "max_content_chars": int(args.compact_max_content_chars),
        "max_total_chars": int(args.compact_max_total_chars),
    }
    cfg = DynamicConfig(
        round_name=args.round_name,
        max_rounds=args.max_rounds,
        static_backend=args.static_backend,
        chief_model=args.chief_model,
        replay_model=args.replay_model,
        dynamic_model=args.dynamic_model,
        success_gate_metric=args.success_gate_metric,
        lambda_weight=args.lambda_weight,
        replay_timeout=args.replay_timeout,
        replay_max_attempt_num=args.replay_max_attempt_num,
        overwrite=bool(args.overwrite),
        compact_cfg=compact_cfg,
        console_log_mode=args.console_log_mode,
        dynamic_root_name=args.dynamic_root_name,
        candidate_source=args.candidate_source,
        initial_selection=args.initial_selection,
        random_seed=args.random_seed,
        use_type_guidance=not bool(args.disable_type_guidance),
    )

    batch_results: list[dict[str, Any]] = []
    counts = {
        "total": 0,
        "baseline_success_skip": 0,
        "dynamic_success": 0,
        "dynamic_fail": 0,
        "error": 0,
    }
    for index, row in enumerate(selected, start=1):
        instance_id = str(row.get("instance_id"))
        record_dir = record_root / instance_id / "record"
        if should_log_pipeline(args.console_log_mode):
            console_logger.info("[chief-loc-dynamic][%s/%s][%s] start", index, len(selected), instance_id)
        try:
            result = run_dynamic_pipeline(record_dir, cfg)
        except Exception as exc:
            result = {
                "instance_id": instance_id,
                "status": "error",
                "final_success": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        batch_results.append(result)
        counts["total"] += 1
        if result.get("status") == "error":
            counts["error"] += 1
        elif result.get("status") == "baseline_success_skip":
            counts["baseline_success_skip"] += 1
            counts["dynamic_success"] += 1
        elif result.get("final_success") is True:
            counts["dynamic_success"] += 1
        else:
            counts["dynamic_fail"] += 1
        _append_jsonl(summary_jsonl, result)
        if should_log_pipeline(args.console_log_mode):
            console_logger.info(
                "[chief-loc-dynamic][%s/%s][%s] done status=%s final_success=%s",
                index,
                len(selected),
                instance_id,
                result.get("status"),
                result.get("final_success"),
            )

    summary = {
        "record_root": str(record_root),
        "static_backend": args.static_backend,
        "summary_jsonl": str(summary_jsonl),
        "summary_file": str(summary_json),
        "counts": counts,
        "results": batch_results,
    }
    result_summary_path = write_result_summary(
        record_root,
        static_backend=args.static_backend,
        instance_ids=[str(row.get("instance_id")) for row in selected],
        dynamic_root_name=args.dynamic_root_name,
        output_path=record_root / (
            f"locagent_result_summary{_experiment_suffix(args)}_{_summary_run_tag(args)}.json"
            if args.static_backend == "chief"
            else f"locagent_result_summary_{args.static_backend}{_experiment_suffix(args)}_{_summary_run_tag(args)}.json"
        ),
    )
    summary["result_summary_file"] = str(result_summary_path)
    summary = relativize_payload(summary)
    _write_json(summary_json, summary)
    emit_short_summary(console_logger, title="chief-loc-dynamic", summary=summary)


if __name__ == "__main__":
    main()
