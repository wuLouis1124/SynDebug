from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pyarrow as pa
import pyarrow.parquet as pq


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object at line {line_no}, got {type(payload).__name__}")
            rows.append(payload)
    return rows


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _convert_row(row: Dict[str, Any], *, level: int) -> Dict[str, Any]:
    return {
        "task_id": _stringify(row.get("id")),
        "Question": _stringify(row.get("task")),
        "Level": str(level),
        "Final answer": _stringify(row.get("answer")),
        "file_name": "",
        "file_path": "",
        "gold_url": _stringify(row.get("gold_url")),
        "explanation": _stringify(row.get("explanation")),
        "difficulty": _stringify(row.get("difficulty")),
        "metadata": _stringify(row.get("metadata")),
        "set": _stringify(row.get("set")),
        "source_dataset": "AssistantBench",
    }


def convert_assistantbench_to_gaia(
    *,
    input_jsonl: Path,
    output_root: Path,
    year: str,
    split: str,
    level: int,
) -> Dict[str, Any]:
    rows = _load_jsonl(input_jsonl)
    converted = [_convert_row(row, level=level) for row in rows]

    split_root = (output_root / year / split).resolve()
    split_root.mkdir(parents=True, exist_ok=True)
    parquet_path = split_root / f"metadata.level{level}.parquet"
    manifest_path = split_root / f"assistantbench_level{level}_conversion_manifest.json"

    table = pa.Table.from_pylist(converted)
    pq.write_table(table, parquet_path)

    manifest = {
        "source_jsonl": str(input_jsonl.resolve()),
        "output_parquet": str(parquet_path),
        "year": year,
        "split": split,
        "level": level,
        "row_count": len(converted),
        "field_mapping": {
            "task_id": "id",
            "Question": "task",
            "Level": f"constant:{level}",
            "Final answer": "answer",
            "file_name": "constant:''",
            "file_path": "constant:''",
            "gold_url": "gold_url",
            "explanation": "explanation",
            "difficulty": "difficulty",
            "metadata": "metadata",
            "set": "set",
            "source_dataset": "constant:'AssistantBench'",
        },
        "sample_preview": converted[:3],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert AssistantBench JSONL into GAIA-compatible parquet.")
    project_root = Path(__file__).resolve().parents[1]
    default_input = project_root / "datasets" / "assistantbench" / "assistant_bench_v1.0_dev.jsonl"
    default_output = project_root / "datasets" / "assistantbench_gaia_compat"
    parser.add_argument(
        "--input-jsonl",
        default=str(default_input),
        help="AssistantBench JSONL path.",
    )
    parser.add_argument(
        "--output-root",
        default=str(default_output),
        help="Root directory that will act as GAIA_ROOT after conversion.",
    )
    parser.add_argument("--year", default="2023")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--level", type=int, default=0)
    args = parser.parse_args()

    manifest = convert_assistantbench_to_gaia(
        input_jsonl=Path(args.input_jsonl).resolve(),
        output_root=Path(args.output_root).resolve(),
        year=str(args.year),
        split=str(args.split),
        level=int(args.level),
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
