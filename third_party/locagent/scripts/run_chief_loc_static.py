from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run static step localization backend on LocAgent record outputs.")
    parser.add_argument("--record-root", required=True, help="Root directory produced by run_chief_loc_record.py")
    parser.add_argument("--data-path", help="Optional local dataset path for index/range based sample selection")
    parser.add_argument("--dataset", help="Optional HF dataset name for sample selection")
    parser.add_argument("--split", default="test", help="Dataset split when using --dataset")
    parser.add_argument("--model", help="CHIEF model name; defaults to CHIEF_MODEL/OPENAI_MODEL/MODEL_NAME")
    parser.add_argument("--static-backend", default="chief", choices=["chief"])
    parser.add_argument("--success-gate-metric", default="entity_hit_at_1")
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--instance-id", action="append", dest="instance_ids", default=[])
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--shard-index", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compact-max-steps", type=int, default=60)
    parser.add_argument("--compact-max-content-chars", type=int, default=1800)
    parser.add_argument("--compact-max-total-chars", type=int, default=120000)
    parser.add_argument("--disable-compaction", action="store_true")
    return parser.parse_args()


def _summary_run_tag(args: argparse.Namespace) -> str:
    if args.start_index is not None or args.end_index is not None:
        start = "none" if args.start_index is None else str(args.start_index)
        end = "none" if args.end_index is None else str(args.end_index)
        return f"range_{start}_{end}"
    if args.num_shards:
        return f"shard_{args.shard_index}_of_{args.num_shards}"
    return "all"


def _list_record_dirs(record_root: Path) -> list[Path]:
    sample_dirs = []
    for child in sorted(record_root.iterdir()):
        if not child.is_dir():
            continue
        record_dir = child / "record"
        if (record_dir / "chief_compatible_history.json").exists():
            sample_dirs.append(record_dir)
    return sample_dirs


def _load_selection_rows(record_root: Path, args: argparse.Namespace, load_benchmark_rows):
    if args.data_path or args.dataset:
        return load_benchmark_rows(
            data_path=args.data_path,
            dataset_name=args.dataset,
            split=args.split,
        )

    manifest_paths = sorted(record_root.glob("record_manifest_*.json"))
    if manifest_paths:
        try:
            manifest = json.loads(manifest_paths[-1].read_text(encoding="utf-8"))
            manifest_data_path = manifest.get("data_path")
            manifest_dataset = manifest.get("dataset_name")
            manifest_split = str(manifest.get("split") or args.split)
            if manifest_data_path or manifest_dataset:
                return load_benchmark_rows(
                    data_path=manifest_data_path,
                    dataset_name=manifest_dataset,
                    split=manifest_split,
                )
        except Exception:
            pass

    return [{"instance_id": record_dir.parent.name} for record_dir in _list_record_dirs(record_root)]


def main() -> None:
    args = _parse_args()
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from chief_loc.dataset import load_benchmark_rows, select_rows
    from chief_loc.path_utils import relativize_payload, to_project_relative_str
    from chief_loc.static_backend import backend_static_dir_name, run_static_backend_for_record_dir

    record_root = Path(args.record_root).resolve()
    if not record_root.exists():
        raise FileNotFoundError(f"Missing record root: {record_root}")

    selected_record_dirs: list[Path]
    if (
        args.data_path
        or args.dataset
        or args.instance_ids
        or args.start_index is not None
        or args.end_index is not None
        or args.num_shards
    ):
        rows = _load_selection_rows(record_root, args, load_benchmark_rows)
        selected_rows = select_rows(
            rows,
            instance_ids=args.instance_ids or None,
            start_index=args.start_index,
            end_index=args.end_index,
            num_shards=args.num_shards or 1,
            shard_index=args.shard_index,
        )
        selected_ids = {str(row["instance_id"]) for row in selected_rows}
        selected_record_dirs = [record_root / instance_id / "record" for instance_id in sorted(selected_ids)]
    else:
        selected_record_dirs = _list_record_dirs(record_root)

    compact_cfg = {
        "disable": bool(args.disable_compaction),
        "max_steps": int(args.compact_max_steps),
        "max_content_chars": int(args.compact_max_content_chars),
        "max_total_chars": int(args.compact_max_total_chars),
    }

    batch_rows = []
    for record_dir in selected_record_dirs:
        if not record_dir.exists():
            batch_rows.append(
                {
                    "instance_id": record_dir.parent.name,
                    "status": "missing_record_dir",
                    "record_dir": to_project_relative_str(record_dir),
                }
            )
            continue
        try:
            result = run_static_backend_for_record_dir(
                record_dir,
                backend=args.static_backend,
                model=args.model,
                overwrite=args.overwrite,
                compact_cfg=compact_cfg,
                success_gate_metric=args.success_gate_metric,
            )
            batch_rows.append(
                {
                    "instance_id": result.get("instance_id") or record_dir.parent.name,
                    "status": "ok",
                    "primary_step": (result.get("pred") or {}).get("primary_step"),
                    "plan_count": (result.get("pred") or {}).get("plan_count"),
                    "candidate_count": len(((result.get("step5") or {}).get("candidate_error_steps") or [])),
                    "output_dir": to_project_relative_str(record_dir.parent / backend_static_dir_name(args.static_backend)),
                }
            )
        except Exception as exc:
            batch_rows.append(
                {
                    "instance_id": record_dir.parent.name,
                    "status": "error",
                    "record_dir": to_project_relative_str(record_dir),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    summary = {
        "static_backend": args.static_backend,
        "total": len(batch_rows),
        "ok": sum(1 for row in batch_rows if row.get("status") == "ok"),
        "error": sum(1 for row in batch_rows if row.get("status") == "error"),
        "missing_record_dir": sum(1 for row in batch_rows if row.get("status") == "missing_record_dir"),
        "rows": batch_rows,
    }
    run_tag = _summary_run_tag(args)
    summary_path = (
        record_root / f"chief_static_batch_summary_{run_tag}.json"
        if args.static_backend == "chief"
        else record_root / f"{args.static_backend}_static_batch_summary_{run_tag}.json"
    )
    summary = relativize_payload(summary)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary_path": to_project_relative_str(summary_path), "total": summary["total"], "ok": summary["ok"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
