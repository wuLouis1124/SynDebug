from __future__ import annotations

import argparse
import json
from pathlib import Path


def _resolve_map_path(llm_dir: Path | None) -> Path:
    base = llm_dir or Path.cwd()
    if base.is_file():
        return base
    candidate = base / "llm_step_map.jsonl"
    if candidate.exists():
        return candidate
    candidate = base / "record" / "llm" / "llm_step_map.jsonl"
    if candidate.exists():
        return candidate
    return base / "llm_step_map.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description="Lookup SynDebug M1 llm_step -> runtime timestamp mapping")
    ap.add_argument("step_idx", type=int)
    ap.add_argument("--llm-dir", default=None, help="Path to llm dir or llm_step_map.jsonl")
    args = ap.parse_args()

    map_path = _resolve_map_path(Path(args.llm_dir) if args.llm_dir else None)
    if not map_path.exists():
        raise SystemExit(f"Mapping file not found: {map_path}")

    row = None
    with map_path.open("r", encoding="utf-8") as f:
        for line in f:
            payload = json.loads(line)
            if int(payload.get("step_idx", -1)) == args.step_idx:
                row = payload
                break

    if row is None:
        raise SystemExit(f"No mapping found for llm step {args.step_idx}")

    print(f"step_idx: {row.get('step_idx')}")
    print(f"runtime_ts_prev: {row.get('runtime_ts_prev')}")
    print(f"runtime_ts_next: {row.get('runtime_ts_next')}")
    print(f"history_len: {row.get('history_len')}")
    print(f"target: {row.get('target')}")


if __name__ == "__main__":
    main()
