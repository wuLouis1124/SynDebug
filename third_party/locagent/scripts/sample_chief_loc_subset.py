#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str | Path, payload: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample a fixed LocAgent subset from CHIEF summary results.")
    parser.add_argument("--chief-summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-failures", type=int, default=13)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-baseline-success", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = _read_json(args.chief_summary)
    rows = payload.get("results")
    if not isinstance(rows, list):
        raise ValueError("chief summary does not contain a results list")

    successes: list[str] = []
    sampled_failure_pool: list[str] = []
    baseline_success_ids: list[str] = []

    for item in rows:
        if not isinstance(item, dict):
            continue
        instance_id = str(item.get("instance_id") or "").strip()
        if not instance_id:
            continue
        baseline_success = bool((item.get("record") or {}).get("baseline_success"))
        final_success = bool((item.get("dynamic") or {}).get("final_success"))
        if baseline_success:
            baseline_success_ids.append(instance_id)
        if final_success and not (args.exclude_baseline_success and baseline_success):
            successes.append(instance_id)
        elif not final_success:
            sampled_failure_pool.append(instance_id)

    if len(sampled_failure_pool) < int(args.num_failures):
        raise ValueError(
            f"Not enough failure samples to draw {args.num_failures}; only {len(sampled_failure_pool)} available."
        )

    rng = random.Random(int(args.seed))
    sampled_failures = sorted(rng.sample(sampled_failure_pool, int(args.num_failures)))
    selected_instance_ids = successes + sampled_failures
    success_set = set(successes)
    samples = [
        {
            "instance_id": instance_id,
            "bucket": "chief_success" if instance_id in success_set else "chief_failure_sampled",
        }
        for instance_id in selected_instance_ids
    ]

    result = {
        "source_summary": str(Path(args.chief_summary).resolve()),
        "seed": int(args.seed),
        "exclude_baseline_success": bool(args.exclude_baseline_success),
        "baseline_success_count_in_source": len(baseline_success_ids),
        "chief_success_count": len(successes),
        "sampled_failure_count": len(sampled_failures),
        "total_selected": len(selected_instance_ids),
        "success_instance_ids": successes,
        "sampled_failure_instance_ids": sampled_failures,
        "selected_instance_ids": selected_instance_ids,
        "samples": samples,
    }
    _write_json(args.output, result)
    print(json.dumps({"output": str(Path(args.output).resolve()), "counts": {
        "chief_success_count": len(successes),
        "sampled_failure_count": len(sampled_failures),
        "total_selected": len(selected_instance_ids),
    }}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
