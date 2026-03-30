from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def _iter_rows(dataset_name: str, split: str) -> Iterable[dict]:
    from datasets import load_dataset  # type: ignore

    ds = load_dataset(dataset_name, split=split)
    for row in ds:
        yield dict(row)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export SWE-bench instances to a local JSONL file."
    )
    parser.add_argument(
        "--dataset",
        default="princeton-nlp/SWE-bench_Verified",
        help="Hugging Face dataset name or local dataset path.",
    )
    parser.add_argument("--split", default="test", help="Dataset split (default: test).")
    parser.add_argument(
        "--instance_id",
        action="append",
        dest="instance_ids",
        default=None,
        help="Instance id to include. Repeat to include multiple ids.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output JSONL path.",
    )

    args = parser.parse_args()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wanted = set(args.instance_ids or [])
    rows_written = 0

    with out_path.open("w", encoding="utf-8") as f:
        for row in _iter_rows(args.dataset, args.split):
            instance_id = str(row.get("instance_id", ""))
            if wanted and instance_id not in wanted:
                continue
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
            rows_written += 1

    if rows_written == 0:
        print(
            "No rows written. Check --instance_id values, --dataset, and --split.",
        )
        return 1

    print(f"Wrote {rows_written} rows to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
