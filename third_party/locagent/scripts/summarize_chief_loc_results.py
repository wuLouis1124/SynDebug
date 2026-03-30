#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LOC_ROOT = Path(__file__).resolve().parents[1]
if str(LOC_ROOT) not in sys.path:
    sys.path.insert(0, str(LOC_ROOT))

from chief_loc.dataset import load_benchmark_rows, load_instance_ids_json, select_rows
from chief_loc.path_utils import relativize_payload, to_project_relative_str


def _list_record_rows(record_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for child in sorted(record_root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "record").exists():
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
    parser = argparse.ArgumentParser(description="Summarize LocAgent record/dynamic results from existing logs.")
    parser.add_argument("--record-root", required=True)
    parser.add_argument("--static-backend", default="chief", choices=["chief"])
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--instance-id", action="append", default=None)
    parser.add_argument("--instance-list-json", default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=1)
    parser.add_argument("--dynamic-root-name", default="dynamic")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def _dynamic_suffix(dynamic_root_name: str) -> str:
    token = str(dynamic_root_name or "dynamic").strip()
    return "" if token == "dynamic" else f"_{token}"


def main() -> None:
    args = parse_args()
    from chief_loc.summary import build_result_summary

    record_root = Path(args.record_root).resolve()
    if not record_root.exists():
        raise FileNotFoundError(f"Missing record root: {record_root}")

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
    instance_ids = [str(row.get("instance_id")) for row in selected]
    payload = build_result_summary(
        record_root,
        static_backend=args.static_backend,
        instance_ids=instance_ids,
        dynamic_root_name=args.dynamic_root_name,
    )

    output_path = (
        Path(args.output).resolve()
        if args.output
        else record_root
        / (
            f"locagent_result_summary{_dynamic_suffix(args.dynamic_root_name)}.json"
            if args.static_backend == "chief"
            else f"locagent_result_summary_{args.static_backend}{_dynamic_suffix(args.dynamic_root_name)}.json"
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = relativize_payload(payload)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "summary_path": to_project_relative_str(output_path),
                "counts": payload.get("counts"),
                "usage_totals": payload.get("usage_totals"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
