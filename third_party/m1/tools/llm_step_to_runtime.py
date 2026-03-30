from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _resolve_map_path(record_dir: str | None, llm_dir: str | None) -> Path:
    if record_dir:
        base = Path(record_dir)
        return base / "llm" / "llm_step_map.jsonl"
    if llm_dir:
        base = Path(llm_dir)
        if base.is_dir():
            return base / "llm_step_map.jsonl"
        return base
    raise ValueError("Either --record_dir or --llm_dir is required")


def _load_map(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Mapping file not found: {path}")
    mapping: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc
            step = int(payload.get("step_idx"))
            mapping[step] = payload
    return mapping


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record_dir", default=None, help="Path to <run>/record directory")
    ap.add_argument("--llm_dir", default=None, help="Path to llm dir or llm_step_map.jsonl")
    ap.add_argument("--llm_step", type=int, required=True)
    ap.add_argument("--prefer", choices=["prev", "next"], default="prev")
    args = ap.parse_args()

    map_path = _resolve_map_path(args.record_dir, args.llm_dir)
    mapping = _load_map(map_path)

    step = int(args.llm_step)
    if step not in mapping:
        available = sorted(mapping)[:10]
        raise SystemExit(f"LLM step {step} not found. Example steps: {available}")

    row = mapping[step]
    ts_prev = row.get("runtime_ts_prev")
    ts_next = row.get("runtime_ts_next")

    suggested = ts_prev if args.prefer == "prev" else ts_next

    print(f"map_path: {map_path}")
    print(f"llm_step: {step}")
    print(f"runtime_ts_prev: {ts_prev}")
    print(f"runtime_ts_next: {ts_next}")
    print(f"history_len: {row.get('history_len')}")
    print(f"suggested_dbg_cutoff: {suggested}")


if __name__ == "__main__":
    main()
