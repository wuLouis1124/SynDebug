from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pyarrow.parquet as pq


def pick_field(example: dict, *names: str, default=None):
    for name in names:
        if name in example and example[name] is not None:
            return example[name]
    return default


def normalize_host_path(raw_path: str | Path) -> Path:
    path = Path(str(raw_path))
    if path.exists():
        return path.resolve()

    raw = str(raw_path).strip()
    windows_match = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
    if windows_match and os.name != "nt":
        drive = windows_match.group(1).lower()
        suffix = windows_match.group(2).replace("\\", "/")
        wsl_path = Path(f"/mnt/{drive}/{suffix}")
        if wsl_path.exists():
            return wsl_path.resolve()

    return path.resolve()


def find_parquet(split_root: Path, level: int) -> Path:
    parquet_path = split_root / f"metadata.level{level}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"No parquet found for level {level} under: {split_root}")
    return parquet_path.resolve()


def load_gaia_example(
    *,
    gaia_root: Path,
    year: str,
    split_name: str,
    index: int,
    level: int,
) -> Tuple[Dict[str, Any], Path, Path]:
    split_root = (gaia_root / year / split_name).resolve()
    parquet_path = find_parquet(split_root, level)

    parquet_file = pq.ParquetFile(parquet_path)
    total_rows = parquet_file.metadata.num_rows
    if index < 0 or index >= total_rows:
        raise IndexError(f"GAIA index out of range: index={index}, total={total_rows}, parquet={parquet_path}")

    table = pq.read_table(parquet_path)
    example = table.slice(index, 1).to_pylist()[0]
    return example, parquet_path, split_root


def _resolve_attachment_paths(
    *,
    file_path: str,
    gaia_root: Path,
    split_root: Path,
) -> Tuple[Path, Optional[Path]]:
    path = Path(file_path)
    candidates: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append(gaia_root / path)
        candidates.append(split_root / path)

    host_abs: Path | None = None
    for candidate in candidates:
        normalized = normalize_host_path(candidate)
        if normalized.exists():
            host_abs = normalized
            break

    if host_abs is None:
        host_abs = normalize_host_path(gaia_root / path if not path.is_absolute() else path)

    rel_to_gaia = None
    try:
        rel_to_gaia = host_abs.relative_to(gaia_root.resolve())
    except Exception:
        rel_to_gaia = None

    return host_abs, rel_to_gaia


def build_task(
    example: dict,
    *,
    index: int,
    gaia_root: Path,
    split_root: Path,
) -> str:
    task_id = pick_field(example, "task_id", default=f"idx_{index}")
    question = pick_field(example, "Question", "question", default="")
    level = pick_field(example, "Level", "level", default="unknown")

    file_path = pick_field(example, "file_path", default=None)
    file_name = pick_field(example, "file_name", default=None)

    host_attachment_abs = None
    docker_attachment_abs = None
    attachment_resolved = False

    if file_path:
        host_attachment_abs, rel_to_gaia = _resolve_attachment_paths(
            file_path=str(file_path),
            gaia_root=gaia_root,
            split_root=split_root,
        )
        attachment_resolved = host_attachment_abs.exists()
        if rel_to_gaia is not None:
            docker_attachment_abs = f"/mnt/gaia/{rel_to_gaia.as_posix()}"

    parts: list[str] = []
    parts.append(f"You are solving a GAIA task. TaskID={task_id}, Level={level}.")
    if attachment_resolved:
        parts.append("Rule: Prefer reading the provided local attachment before browsing the internet.")
    else:
        parts.append("Rule: No verified local attachment path is available for this sample. Do NOT ask FileSurfer to inspect /mnt/gaia unless an explicit attachment path is provided below.")
    parts.append("Rule: Use the internet only when the task cannot be completed from the provided local attachment or when no verified local attachment exists.")
    parts.append("Rule: Do not ask the user to provide missing documents, excerpts, or manual lookups. If one source or tool fails, switch to another source or tool and continue autonomously.")
    parts.append("Rule: If you decide to execute code, keep it minimal and explain why first.")
    parts.append("Rule: If you run code in the executor, /mnt/out is mounted read-write.")
    parts.append("Rule: Do not spend more than one turn rewriting fact sheets, restating plans, or explaining process. After at most one planning turn, take a concrete action.")
    parts.append("Rule: If a verified local attachment exists, your first concrete action must inspect it with FileSurfer or ComputerTerminal before any web search.")
    parts.append("Rule: A response that only rewrites plans, hunches, or fact sheets without delegating or executing a concrete tool action counts as no progress; immediately switch to a concrete tool step.")
    parts.append("Rule: ComputerTerminal executes only literal ```python``` or ```sh``` blocks. Do not send ComputerTerminal plain-English instructions.")
    parts.append("Rule: If code must be written or revised, assign that step to Coder first. Use ComputerTerminal only after Coder has produced a runnable code block.")
    parts.append("Rule: For local spreadsheets, PDFs, and structured files, prefer either FileSurfer for direct inspection or Coder -> ComputerTerminal for scripted extraction.")

    if attachment_resolved and host_attachment_abs:
        parts.append(f"\nHost attachment path (for FileSurfer): {str(host_attachment_abs)}")
        if docker_attachment_abs:
            parts.append("Rule: If you run code in the executor, you can access mounted paths:")
            parts.append("  - GAIA attachment subtree is mounted read-only at /mnt/gaia")
            parts.append(f"Docker attachment path (for code execution): {docker_attachment_abs}")
        if file_name:
            parts.append(f"Attachment name: {file_name}")
        parts.append("Use FileSurfer to read the host attachment if needed. Use the docker path if you write code.")
        parts.append("Mandatory first move for this sample: inspect the attachment and extract the exact rows or cells needed for the answer.")
    elif file_path:
        parts.append(f"\nAttachment metadata was provided but the path could not be resolved on this machine: {file_path}")
        if file_name:
            parts.append(f"Attachment name: {file_name}")
        parts.append("Treat this sample as having no verified local attachment and switch to web or other available sources if needed.")

    parts.append("\nQuestion:\n" + str(question))
    parts.append("\nReturn only the final answer at the end.")
    return "\n".join(parts)


def load_gaia_task(
    *,
    gaia_root: str | Path,
    year: str,
    split_name: str,
    index: int,
    level: int,
) -> tuple[str, str, dict]:
    normalized_root = normalize_host_path(gaia_root)
    example, parquet_path, split_root = load_gaia_example(
        gaia_root=normalized_root,
        year=year,
        split_name=split_name,
        index=index,
        level=level,
    )
    task = build_task(example, index=index, gaia_root=normalized_root, split_root=split_root)
    task_id = str(pick_field(example, "task_id", default=f"l{level}_i{index}"))
    run_id = f"gaia_l{level}_i{index}"
    meta = {
        "task_id": task_id,
        "run_id": run_id,
        "question": pick_field(example, "Question", "question", default=""),
        "ground_truth": pick_field(
            example,
            "Final answer",
            "final_answer",
            "final answer",
            "Answer",
            "answer",
            "ground_truth",
            default="",
        ),
        "level": pick_field(example, "Level", "level", default=level),
        "file_path": pick_field(example, "file_path", default=None),
        "file_name": pick_field(example, "file_name", default=None),
        "parquet_path": str(parquet_path),
        "split_root": str(split_root),
        "gaia_root": str(normalized_root),
        "year": year,
        "split": split_name,
        "index": index,
    }
    return task, run_id, meta
