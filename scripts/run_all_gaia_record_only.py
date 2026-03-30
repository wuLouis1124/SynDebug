#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable

ASE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ASE_ROOT / "src"

if str(ASE_ROOT) not in sys.path:
    sys.path.insert(0, str(ASE_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from syndebug.chief.gaia_answer_eval import evaluate_history_answer, resolve_ground_truth_for_run
from syndebug.chief.runtime_history_builder import build_runtime_semantic_log

SIMULATION_RUNNER = ASE_ROOT / "scripts" / "m1_record_runner.py"

LEVEL_TOTALS = {
    0: 33,
    2: 86,
    3: 26,
}

# Fixed skip indices used by the public reproduction preset.
LEVEL_SKIP_INDICES = {
    0: set(),
    2: {
        1, 2, 4, 6, 13, 17, 20, 28, 30, 31, 35, 42, 46, 47, 51, 55, 59, 60,
        66, 67, 68, 74, 75, 76, 83,
    },
    3: {6, 7, 15, 18, 19, 22},
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GAIA/level0-2-3 record-only collection with 4 repeats per sample."
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        type=int,
        default=[0, 2, 3],
        help="GAIA levels to include. Defaults to 0 2 3.",
    )
    parser.add_argument(
        "--repeat-count",
        type=int,
        default=4,
        help="Number of pure record repeats per selected sample.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split the selected sample list into N shards.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=1,
        help="1-based shard index to run.",
    )
    parser.add_argument(
        "--year",
        default=os.environ.get("GAIA_YEAR", "2023"),
        help="GAIA year.",
    )
    parser.add_argument(
        "--split",
        default=os.environ.get("GAIA_SPLIT", "validation"),
        help="GAIA split.",
    )
    parser.add_argument(
        "--gaia-root",
        default=os.environ.get("GAIA_ROOT", str(ASE_ROOT / "datasets" / "gaia")),
        help="GAIA root directory.",
    )
    parser.add_argument(
        "--output-root",
        default=str(ASE_ROOT / "logs" / "record-only"),
        help="Output root for record-only artifacts.",
    )
    parser.add_argument(
        "--port",
        default="8081",
        help="AgDebugger port used by m1_record_runner.py.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("M1_MODEL") or os.environ.get("OPENAI_MODEL"),
        help="M1 model to use. Defaults to env.",
    )
    parser.add_argument(
        "--browser-data-dir",
        default="",
        help="Optional browser profile directory to inject into simulation_runner env.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing repeat directory before rerunning it.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
        help="Pause between runs to reduce port/browser churn.",
    )
    return parser.parse_args()


def _selected_labels_for_levels(levels: Iterable[int]) -> list[str]:
    labels: list[str] = []
    for level in levels:
        if level not in LEVEL_TOTALS:
            raise ValueError(f"Unsupported level: {level}")
        skip = LEVEL_SKIP_INDICES.get(level, set())
        total = LEVEL_TOTALS[level]
        for index in range(total):
            if index in skip:
                continue
            labels.append(f"gaia_l{level}_i{index}")
    return labels


def _shard_labels(labels: list[str], num_shards: int, shard_index: int) -> list[str]:
    if num_shards <= 0:
        raise ValueError("num_shards must be >= 1")
    if not (1 <= shard_index <= num_shards):
        raise ValueError("shard_index must be within [1, num_shards]")
    base = len(labels) // num_shards
    remainder = len(labels) % num_shards
    start = 0
    for current in range(1, num_shards + 1):
        size = base + (1 if current <= remainder else 0)
        end = start + size
        if current == shard_index:
            return labels[start:end]
        start = end
    return []


def _parse_run_label(run_label: str) -> tuple[int, int]:
    match = re.fullmatch(r"gaia_l(\d+)_i(\d+)", str(run_label).strip())
    if not match:
        raise ValueError(f"Invalid run label: {run_label}")
    return int(match.group(1)), int(match.group(2))


def _repeat_tag(repeat_idx: int) -> str:
    return f"repeat_{repeat_idx + 1:02d}"


def _repeat_dir(output_root: Path, run_label: str, repeat_idx: int) -> Path:
    return output_root / run_label / _repeat_tag(repeat_idx)


def _expected_files(run_dir: Path, run_label: str) -> dict[str, Path]:
    return {
        "history_json": run_dir / f"{run_label}_history.json",
        "session_metadata": run_dir / "session_metadata.json",
        "runtime_semantic_history": run_dir / "runtime_semantic_history.json",
    }


def _is_complete_run(run_dir: Path, run_label: str) -> bool:
    expected = _expected_files(run_dir, run_label)
    if not all(path.exists() for path in expected.values()):
        return False
    try:
        payload = json.loads(expected["session_metadata"].read_text(encoding="utf-8"))
    except Exception:
        return False
    eval_payload = payload.get("record_answer_eval")
    return isinstance(eval_payload, dict) and "answer_correct" in eval_payload


def _has_minimal_record_artifacts(run_dir: Path, run_label: str) -> bool:
    expected = _expected_files(run_dir, run_label)
    return expected["history_json"].exists() and expected["session_metadata"].exists()


def _cleanup_repeat_dir(run_dir: Path, run_label: str) -> None:
    keep_names = {
        f"{run_label}_history.json",
        "session_metadata.json",
        "runtime_semantic_history.json",
    }
    if not run_dir.exists():
        return
    for child in run_dir.iterdir():
        if child.name in keep_names and child.is_file():
            continue
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except FileNotFoundError:
                pass


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _run_single_record(
    *,
    args: argparse.Namespace,
    output_root: Path,
    run_label: str,
    repeat_idx: int,
) -> dict[str, object]:
    level, index = _parse_run_label(run_label)
    run_dir = _repeat_dir(output_root, run_label, repeat_idx)
    tag = _repeat_tag(repeat_idx)
    started_at = time.time()

    if run_dir.exists() and args.overwrite:
        shutil.rmtree(run_dir, ignore_errors=True)

    if _is_complete_run(run_dir, run_label):
        return {
            "run_label": run_label,
            "level": level,
            "index": index,
            "repeat": tag,
            "status": "skipped_existing",
            "run_dir": str(run_dir),
            "elapsed_seconds": 0.0,
        }

    cmd = [
        sys.executable,
        str(SIMULATION_RUNNER),
        "--dataset",
        "gaia",
        "--index",
        str(index),
        "--level",
        str(level),
        "--year",
        str(args.year),
        "--split",
        str(args.split),
        "--gaia-root",
        str(Path(args.gaia_root).resolve()),
        "--port",
        str(args.port),
        "--round",
        tag,
        "--auto-exit",
    ]
    if args.model:
        cmd.extend(["--model", str(args.model)])

    env = os.environ.copy()
    env["M1_GAIA_LOG_ROOT"] = str(output_root)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    if args.browser_data_dir:
        env["M1_WS_BROWSER_DATA_DIR"] = str(Path(args.browser_data_dir).resolve())

    completed = subprocess.run(
        cmd,
        cwd=str(ASE_ROOT),
        env=env,
        check=False,
    )

    expected = _expected_files(run_dir, run_label)
    history_json_path = expected["history_json"]
    session_meta_path = expected["session_metadata"]
    if completed.returncode != 0:
        # m1_record_runner.py uses SIGINT for normal auto-exit, which often yields
        # a non-zero return code even though artifacts were already flushed.
        for _ in range(10):
            if _has_minimal_record_artifacts(run_dir, run_label):
                break
            time.sleep(0.5)

    if not history_json_path.exists() or not session_meta_path.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
        return {
            "run_label": run_label,
            "level": level,
            "index": index,
            "repeat": tag,
            "status": "record_failed",
            "run_dir": str(run_dir),
            "returncode": completed.returncode,
            "elapsed_seconds": round(time.time() - started_at, 2),
        }

    ground_truth = resolve_ground_truth_for_run(run_label, run_dir=run_dir)
    build_runtime_semantic_log(
        history_json_path=history_json_path,
        output_path=expected["runtime_semantic_history"],
        ground_truth=ground_truth,
    )
    answer_eval = evaluate_history_answer(
        history_json_path=history_json_path,
        run_label=run_label,
        run_dir=run_dir,
        enable_llm_judge=True,
    )
    session_meta = json.loads(session_meta_path.read_text(encoding="utf-8"))
    session_meta["record_answer_eval"] = answer_eval
    session_meta_path.write_text(
        json.dumps(session_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _cleanup_repeat_dir(run_dir, run_label)

    final_files = sorted(str(path.name) for path in run_dir.iterdir())
    return {
        "run_label": run_label,
        "level": level,
        "index": index,
        "repeat": tag,
        "status": "ok",
        "run_dir": str(run_dir),
        "returncode": completed.returncode,
        "elapsed_seconds": round(time.time() - started_at, 2),
        "files": final_files,
    }


def main() -> None:
    args = _parse_args()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    selected_labels = _selected_labels_for_levels(args.levels)
    shard_labels = _shard_labels(selected_labels, args.num_shards, args.shard_index)

    started_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = output_root / (
        f"record_only_summary_shard{args.shard_index:02d}_of_{args.num_shards:02d}_{started_ts}.jsonl"
    )
    manifest_path = output_root / (
        f"record_only_manifest_shard{args.shard_index:02d}_of_{args.num_shards:02d}_{started_ts}.json"
    )

    manifest = {
        "started_at": started_ts,
        "levels": args.levels,
        "repeat_count": args.repeat_count,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "gaia_root": str(Path(args.gaia_root).resolve()),
        "output_root": str(output_root),
        "port": str(args.port),
        "model": args.model,
        "selected_total": len(selected_labels),
        "selected_this_shard": len(shard_labels),
        "labels": shard_labels,
        "counts_by_level": {
            str(level): len([label for label in shard_labels if label.startswith(f"gaia_l{level}_")])
            for level in args.levels
        },
    }
    _write_json(manifest_path, manifest)

    print(
        f"[record-only] levels={args.levels} total_selected={len(selected_labels)} "
        f"shard={args.shard_index}/{args.num_shards} shard_samples={len(shard_labels)}"
    )
    if shard_labels:
        print(f"[record-only] first={shard_labels[0]} last={shard_labels[-1]}")
    print(f"[record-only] manifest -> {manifest_path}")
    print(f"[record-only] summary  -> {summary_path}")

    total_runs = len(shard_labels) * int(args.repeat_count)
    completed_runs = 0
    for sample_idx, run_label in enumerate(shard_labels, start=1):
        print(f"[record-only][sample {sample_idx}/{len(shard_labels)}] {run_label}")
        for repeat_idx in range(int(args.repeat_count)):
            result = _run_single_record(
                args=args,
                output_root=output_root,
                run_label=run_label,
                repeat_idx=repeat_idx,
            )
            completed_runs += 1
            result["completed_runs"] = completed_runs
            result["total_runs"] = total_runs
            _append_jsonl(summary_path, result)
            status = result["status"]
            repeat = result["repeat"]
            elapsed = result["elapsed_seconds"]
            print(f"[record-only][{run_label}][{repeat}] {status} ({elapsed}s)")
            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)


if __name__ == "__main__":
    main()
