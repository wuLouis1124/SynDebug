#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

LOC_ROOT = Path(__file__).resolve().parents[1]
if str(LOC_ROOT) not in sys.path:
    sys.path.insert(0, str(LOC_ROOT))

from chief_loc.dataset import load_benchmark_rows, select_rows
from chief_loc.path_utils import relativize_payload, to_project_relative_str


def _list_record_rows(record_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for child in sorted(record_root.iterdir()):
        if not child.is_dir():
            continue
        history_path = child / "record" / "chief_compatible_history.json"
        if history_path.exists():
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
    parser = argparse.ArgumentParser(description="Collect record-level chief_compatible_history.json files into one directory.")
    parser.add_argument("--record-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--instance-id", action="append", default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record_root = Path(args.record_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not record_root.exists():
        raise FileNotFoundError(f"Missing record root: {record_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_selection_rows(record_root, args)
    selected = select_rows(
        rows,
        instance_ids=args.instance_id,
        start_index=args.start_index,
        end_index=args.end_index,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )

    manifest_rows: list[dict[str, str]] = []
    for row in selected:
        instance_id = str(row.get("instance_id"))
        source_path = record_root / instance_id / "record" / "chief_compatible_history.json"
        target_path = output_dir / f"{instance_id}_role_content_step.json"
        if not source_path.exists():
            continue
        if target_path.exists() and not args.overwrite:
            manifest_rows.append(
                {
                    "instance_id": instance_id,
                    "source_path": to_project_relative_str(source_path),
                    "target_path": to_project_relative_str(target_path),
                    "status": "exists",
                }
            )
            continue
        shutil.copy2(source_path, target_path)
        manifest_rows.append(
            {
                "instance_id": instance_id,
                "source_path": to_project_relative_str(source_path),
                "target_path": to_project_relative_str(target_path),
                "status": "copied",
            }
        )

    summary = {
        "record_root": to_project_relative_str(record_root),
        "output_dir": to_project_relative_str(output_dir),
        "total_selected": len(selected),
        "copied": sum(1 for row in manifest_rows if row.get("status") == "copied"),
        "exists": sum(1 for row in manifest_rows if row.get("status") == "exists"),
        "rows": manifest_rows,
    }
    summary_path = output_dir / "history_collection_summary.json"
    summary = relativize_payload(summary)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary_path": to_project_relative_str(summary_path), "copied": summary["copied"], "exists": summary["exists"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
