from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def _load_local_json(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        if isinstance(payload.get("samples"), list):
            return [dict(item) for item in payload["samples"] if isinstance(item, dict)]
        return [dict(payload)]
    raise ValueError(f"Unsupported json root in {path}")


def _load_local_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(dict(row))
    return rows


def _load_with_datasets(*, dataset_name: str | None, split: str, data_path: Path | None) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependency 'datasets'. Install LocAgent requirements before running chief_loc scripts."
        ) from exc

    if data_path is not None:
        suffix = data_path.suffix.lower()
        if suffix == ".parquet":
            ds = load_dataset("parquet", data_files=str(data_path), split="train")
        elif suffix in {".jsonl", ".json"}:
            ds = load_dataset("json", data_files=str(data_path), split="train")
        else:
            raise ValueError(f"Unsupported local dataset file: {data_path}")
    else:
        if not dataset_name:
            raise ValueError("Either dataset_name or data_path must be provided")
        ds = load_dataset(dataset_name, split=split)
    return [dict(row) for row in ds]


def load_benchmark_rows(
    *,
    dataset_name: str | None = None,
    split: str = "test",
    data_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    if data_path is not None:
        path = Path(data_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        if path.suffix.lower() == ".json":
            return _load_local_json(path)
        if path.suffix.lower() == ".jsonl":
            return _load_local_jsonl(path)
        return _load_with_datasets(dataset_name=None, split=split, data_path=path)
    return _load_with_datasets(dataset_name=dataset_name, split=split, data_path=None)


def load_instance_ids_json(path: str | Path) -> list[str]:
    payload = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
    values: list[str] = []

    def _append(raw: Any) -> None:
        text = str(raw or "").strip()
        if text:
            values.append(text)

    def _handle_entry(entry: Any) -> None:
        if isinstance(entry, str):
            _append(entry)
            return
        if isinstance(entry, int):
            _append(entry)
            return
        if isinstance(entry, dict):
            for key in ("instance_id", "run_label", "sample_id", "id"):
                value = entry.get(key)
                if value is not None and str(value).strip():
                    _append(value)
                    return

    if isinstance(payload, list):
        for item in payload:
            _handle_entry(item)
    elif isinstance(payload, dict):
        for key in (
            "selected_instance_ids",
            "instance_ids",
            "success_instance_ids",
            "sampled_failure_instance_ids",
            "failure_instance_ids",
        ):
            raw = payload.get(key)
            if isinstance(raw, list):
                for item in raw:
                    _handle_entry(item)
                break
        else:
            for key in ("samples", "entries", "results"):
                raw = payload.get(key)
                if isinstance(raw, list):
                    for item in raw:
                        _handle_entry(item)
                    break
    else:
        raise ValueError(f"Unsupported instance-list json root: {type(payload).__name__}")

    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            deduped.append(value)
    return deduped


def _normalize_entity_name(value: str) -> str:
    entity = str(value or "").strip()
    if entity.endswith(".__init__"):
        entity = entity[: -len(".__init__")]
    return entity


def derive_ground_truth(instance: dict[str, Any]) -> dict[str, list[str]]:
    files: list[str] = []
    modules: list[str] = []
    entities: list[str] = []

    edit_functions = instance.get("edit_functions")
    if isinstance(edit_functions, list) and edit_functions:
        for raw in edit_functions:
            if not isinstance(raw, str) or ":" not in raw:
                continue
            file_name, entity_name = raw.split(":", 1)
            file_name = file_name.strip()
            entity_name = _normalize_entity_name(entity_name)
            if file_name and file_name not in files:
                files.append(file_name)
            if entity_name:
                module_name = entity_name.split(".")[0]
                module_id = f"{file_name}:{module_name}" if file_name else ""
                if module_id and module_id not in modules:
                    modules.append(module_id)
                entity_id = f"{file_name}:{entity_name}" if file_name else ""
                if entity_id and entity_id not in entities:
                    entities.append(entity_id)

    gt_file_changes = instance.get("gt_file_changes") or instance.get("file_changes")
    if isinstance(gt_file_changes, list):
        for item in gt_file_changes:
            if not isinstance(item, dict):
                continue
            file_name = str(item.get("file") or "").strip()
            if file_name and file_name not in files:
                files.append(file_name)
            changes = item.get("changes") or {}
            if isinstance(changes, dict):
                for module in changes.get("edited_modules", []) or []:
                    module_name = str(module or "").strip()
                    if module_name and module_name not in modules:
                        modules.append(module_name)
                for entity in changes.get("edited_entities", []) or []:
                    entity_name = _normalize_entity_name(str(entity or "").strip())
                    if entity_name and entity_name not in entities:
                        entities.append(entity_name)

    if not files:
        patch = instance.get("patch")
        if isinstance(patch, str) and patch.strip():
            try:
                from util.benchmark.parse_patch import get_oracle_filenames

                for file_name in sorted(get_oracle_filenames(patch)):
                    if file_name.endswith(".py") and file_name not in files:
                        files.append(file_name)
            except Exception:
                pass

    return {
        "files": files,
        "modules": modules,
        "entities": entities,
    }


def select_rows(
    rows: Iterable[dict[str, Any]],
    *,
    instance_ids: Iterable[str] | None = None,
    start_index: int | None = None,
    end_index: int | None = None,
    num_shards: int = 1,
    shard_index: int = 1,
) -> list[dict[str, Any]]:
    selected = [dict(row) for row in rows]

    if instance_ids:
        wanted = {str(item).strip() for item in instance_ids if str(item).strip()}
        selected = [row for row in selected if str(row.get("instance_id")) in wanted]

    if start_index is not None or end_index is not None:
        start = 0 if start_index is None else int(start_index)
        end = len(selected) - 1 if end_index is None else int(end_index)
        selected = selected[start : end + 1]

    if num_shards > 1:
        if not (1 <= shard_index <= num_shards):
            raise ValueError("shard_index must be within [1, num_shards]")
        base = len(selected) // num_shards
        remainder = len(selected) % num_shards
        cursor = 0
        for current in range(1, num_shards + 1):
            size = base + (1 if current <= remainder else 0)
            chunk = selected[cursor : cursor + size]
            if current == shard_index:
                return chunk
            cursor += size
        return []

    return selected
