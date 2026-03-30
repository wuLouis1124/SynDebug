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

from chief_loc.dataset import load_instance_ids_json, select_rows


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str | Path, payload: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_step(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    text = str(value or "").strip()
    if not text:
        return None
    if text.lower().startswith("step") and text[4:].isdigit():
        return int(text[4:])
    if text.lstrip("-").isdigit():
        return int(text)
    return None


def _list_rows(record_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for child in sorted(record_root.iterdir()):
        if child.is_dir() and (child / "record").exists():
            rows.append({"instance_id": child.name})
    return rows


def _find_successful_round(dynamic_summary: dict[str, Any]) -> dict[str, Any] | None:
    rounds = dynamic_summary.get("rounds")
    if not isinstance(rounds, list):
        return None
    for item in rounds:
        if isinstance(item, dict) and bool(item.get("replay_success")):
            return item
    return None


def _resolve_initial_candidate_steps(sample_dir: Path, dynamic_summary: dict[str, Any], dynamic_root_name: str) -> list[dict[str, Any]]:
    configured = dynamic_summary.get("initial_chief_static_dir")
    candidates: list[Path] = []
    if isinstance(configured, str) and configured.strip():
        candidates.append(Path(configured).resolve() / "candidate_set.json")
    candidates.append((sample_dir / dynamic_root_name / "initial_chief_static" / "candidate_set.json").resolve())

    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if not path.exists():
            continue
        payload = _read_json(path)
        steps = payload.get("candidate_error_steps")
        if isinstance(steps, list):
            return [item for item in steps if isinstance(item, dict)]
    return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze whether CHIEF's initial ranking already contains the eventually successful step in top-k.")
    parser.add_argument("--record-root", required=True)
    parser.add_argument("--sample-json", default=None)
    parser.add_argument("--instance-id", action="append", default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=1)
    parser.add_argument("--dynamic-root-name", default="dynamic")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record_root = Path(args.record_root).resolve()
    if not record_root.exists():
        raise FileNotFoundError(f"Missing record root: {record_root}")

    rows = _list_rows(record_root)
    selected_instance_ids = list(args.instance_id or [])
    if args.sample_json:
        selected_instance_ids.extend(load_instance_ids_json(args.sample_json))
    selected = select_rows(
        rows,
        instance_ids=selected_instance_ids,
        start_index=args.start_index,
        end_index=args.end_index,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )

    details: list[dict[str, Any]] = []
    for row in selected:
        instance_id = str(row.get("instance_id") or "").strip()
        sample_dir = record_root / instance_id
        record_result = _read_json(sample_dir / "record" / "record_result.json")
        dynamic_summary_path = sample_dir / args.dynamic_root_name / "dynamic_summary.json"
        dynamic_summary = _read_json(dynamic_summary_path) if dynamic_summary_path.exists() else {}
        baseline_success = bool(record_result.get("baseline_success"))
        successful_round = _find_successful_round(dynamic_summary)
        successful_step = _normalize_step((successful_round or {}).get("selected_primary_step"))
        candidate_steps = _resolve_initial_candidate_steps(sample_dir, dynamic_summary, args.dynamic_root_name)
        rank = None
        if successful_step is not None:
            for index, item in enumerate(candidate_steps, start=1):
                if _normalize_step(item.get("step_id")) == successful_step:
                    rank = index
                    break
        details.append(
            {
                "instance_id": instance_id,
                "baseline_success": baseline_success,
                "dynamic_final_success": bool(dynamic_summary.get("final_success")),
                "successful_round_name": (successful_round or {}).get("round_name"),
                "successful_step_id": successful_step,
                "successful_step_rank_in_initial_candidates": rank,
                "initial_candidate_count": len(candidate_steps),
                "topk_hit": {f"top_{k}": bool(rank is not None and rank <= k) for k in range(1, 6)},
            }
        )

    eligible = [item for item in details if item.get("successful_step_rank_in_initial_candidates") is not None]
    summary = {
        "record_root": str(record_root),
        "dynamic_root_name": args.dynamic_root_name,
        "selected_count": len(details),
        "eligible_success_count": len(eligible),
        "baseline_success_count": sum(1 for item in details if bool(item.get("baseline_success"))),
        "topk_on_selected": {
            f"top_{k}": {
                "hit_count": sum(1 for item in details if bool((item.get("topk_hit") or {}).get(f"top_{k}"))),
                "rate": round(
                    100.0 * sum(1 for item in details if bool((item.get("topk_hit") or {}).get(f"top_{k}"))) / max(1, len(details)),
                    2,
                ),
            }
            for k in range(1, 6)
        },
        "topk_on_eligible_successes": {
            f"top_{k}": {
                "hit_count": sum(1 for item in eligible if bool((item.get("topk_hit") or {}).get(f"top_{k}"))),
                "rate": round(
                    100.0 * sum(1 for item in eligible if bool((item.get("topk_hit") or {}).get(f"top_{k}"))) / max(1, len(eligible)),
                    2,
                ),
            }
            for k in range(1, 6)
        },
        "details": details,
    }

    output_path = (
        Path(args.output).resolve()
        if args.output
        else (record_root / f"chief_topk_hits_{args.dynamic_root_name}.json").resolve()
    )
    _write_json(output_path, summary)
    print(json.dumps({
        "output": str(output_path),
        "selected_count": summary["selected_count"],
        "eligible_success_count": summary["eligible_success_count"],
        "topk_on_selected": summary["topk_on_selected"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
