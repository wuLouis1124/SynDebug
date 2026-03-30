from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read_parquet(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq  # type: ignore

        table = pq.read_table(path)
        return table.to_pylist()
    except Exception:
        import pandas as pd  # type: ignore

        df = pd.read_parquet(path)
        return df.to_dict(orient="records")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert a local SWE-bench parquet file to JSONL instances."
    )
    parser.add_argument("--parquet", required=True, help="Path to parquet file.")
    parser.add_argument(
        "--instance_id",
        action="append",
        dest="instance_ids",
        default=None,
        help="Instance id to include. Repeat to include multiple ids.",
    )
    parser.add_argument("--out", required=True, help="Output JSONL path.")
    args = parser.parse_args()

    parquet_path = Path(args.parquet).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wanted = set(args.instance_ids or [])
    rows = _read_parquet(parquet_path)
    written = 0

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            instance_id = str(row.get("instance_id", ""))
            if wanted and instance_id not in wanted:
                continue
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
            written += 1

    if written == 0:
        print("No rows written. Check --instance_id and parquet contents.")
        return 1

    print(f"Wrote {written} rows to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

