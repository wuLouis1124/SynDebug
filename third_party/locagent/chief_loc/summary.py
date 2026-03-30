from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .path_utils import relativize_payload
from .static_backend import backend_initial_static_dir_name, backend_static_dir_name
from .static_backend import normalize_static_backend


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def _empty_usage() -> dict[str, Any]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost($)": 0.0,
    }


def _normalize_usage(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return _empty_usage()
    prompt_tokens = _safe_int(value.get("prompt_tokens"))
    completion_tokens = _safe_int(value.get("completion_tokens"))
    total_tokens = _safe_int(value.get("total_tokens"))
    if total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost($)": round(_safe_float(value.get("cost($)")), 5),
    }


def _merge_usage(items: list[dict[str, Any]]) -> dict[str, Any]:
    normalized = [_normalize_usage(item) for item in items if isinstance(item, dict)]
    prompt_tokens = sum(_safe_int(item.get("prompt_tokens")) for item in normalized)
    completion_tokens = sum(_safe_int(item.get("completion_tokens")) for item in normalized)
    total_tokens = sum(_safe_int(item.get("total_tokens")) for item in normalized)
    cost = round(sum(_safe_float(item.get("cost($)")) for item in normalized), 5)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost($)": cost,
    }


def _dynamic_dir(sample_dir: Path, static_backend: str, dynamic_root_name: str = "dynamic") -> Path:
    backend = normalize_static_backend(static_backend)
    root_name = str(dynamic_root_name or "dynamic").strip() or "dynamic"
    base = sample_dir / root_name
    return base if backend == "chief" else (base / backend)


def _dynamic_summary_path(sample_dir: Path, static_backend: str, dynamic_root_name: str = "dynamic") -> Path:
    return _dynamic_dir(sample_dir, static_backend, dynamic_root_name) / "dynamic_summary.json"


def _load_usage_from_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return _empty_usage()
    try:
        payload = _load_json(path)
    except Exception:
        return _empty_usage()
    if isinstance(payload, dict):
        return _normalize_usage(payload.get("usage"))
    return _empty_usage()


def _load_initial_static_usage(
    sample_path: Path,
    dynamic_summary: dict[str, Any],
    static_backend: str,
    dynamic_root_name: str = "dynamic",
) -> tuple[dict[str, Any], str | None]:
    configured_dir = dynamic_summary.get("initial_chief_static_dir")
    candidates: list[Path] = []
    if isinstance(configured_dir, str) and configured_dir.strip():
        candidates.append(Path(configured_dir).resolve())
    candidates.append((_dynamic_dir(sample_path, static_backend, dynamic_root_name) / backend_initial_static_dir_name(static_backend)).resolve())
    candidates.append((sample_path / backend_static_dir_name(static_backend)).resolve())
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        row_path = candidate / "chief_result_row.json"
        if row_path.exists():
            return _load_usage_from_file(row_path), str(candidate)
    return _empty_usage(), None


def _round_usage_from_summary(round_summary: dict[str, Any], key: str, file_key: str) -> dict[str, Any]:
    usage = round_summary.get(key)
    normalized = _normalize_usage(usage)
    if any(normalized.values()):
        return normalized
    raw_path = round_summary.get(file_key)
    if isinstance(raw_path, str) and raw_path.strip():
        return _load_usage_from_file(Path(raw_path))
    return _empty_usage()


def summarize_sample_dir(
    sample_dir: str | Path,
    *,
    static_backend: str = "chief",
    dynamic_root_name: str = "dynamic",
) -> dict[str, Any]:
    sample_path = Path(sample_dir).resolve()
    record_dir = sample_path / "record"

    record_result_path = record_dir / "record_result.json"
    record_eval_path = record_dir / "locagent_eval.json"
    dynamic_summary_path = _dynamic_summary_path(sample_path, static_backend, dynamic_root_name)

    record_result = _load_json(record_result_path) if record_result_path.exists() else {}
    record_eval = _load_json(record_eval_path) if record_eval_path.exists() else {}
    dynamic_summary = _load_json(dynamic_summary_path) if dynamic_summary_path.exists() else {}
    initial_static_usage, initial_static_dir = _load_initial_static_usage(
        sample_path,
        dynamic_summary,
        static_backend,
        dynamic_root_name,
    )

    rounds = dynamic_summary.get("rounds") if isinstance(dynamic_summary.get("rounds"), list) else []
    replay_rounds: list[dict[str, Any]] = []
    replay_usage_items: list[dict[str, Any]] = []
    round_static_usage_items: list[dict[str, Any]] = []
    rerank_usage_items: list[dict[str, Any]] = []
    successful_round_name = None
    final_replay_eval_metrics = None

    for round_summary in rounds:
        if not isinstance(round_summary, dict):
            continue
        replay_block = round_summary.get("replay")
        if not isinstance(replay_block, dict):
            continue
        replay_usage = _normalize_usage(replay_block.get("usage"))
        chief_usage = _round_usage_from_summary(round_summary, "chief_usage", "chief_result_row_file")
        rerank_usage = _round_usage_from_summary(round_summary, "dynamic_update_usage", "dynamic_update_raw_file")
        round_total_usage = _merge_usage([chief_usage, rerank_usage, replay_usage])
        replay_usage_items.append(replay_usage)
        round_static_usage_items.append(chief_usage)
        rerank_usage_items.append(rerank_usage)
        row = {
            "round_name": round_summary.get("round_name"),
            "status": round_summary.get("status"),
            "replay_success": bool(round_summary.get("replay_success")),
            "selected_primary_step": round_summary.get("selected_primary_step"),
            "selected_primary_message": round_summary.get("selected_primary_message"),
            "replay_eval_metrics": round_summary.get("replay_eval_metrics"),
            "chief_usage": chief_usage,
            "dynamic_rerank_usage": rerank_usage,
            "replay_usage": replay_usage,
            "round_total_usage": round_total_usage,
        }
        replay_rounds.append(row)
        if bool(round_summary.get("replay_success")):
            successful_round_name = round_summary.get("round_name")
            final_replay_eval_metrics = round_summary.get("replay_eval_metrics")
            break
        final_replay_eval_metrics = round_summary.get("replay_eval_metrics")

    record_usage = _normalize_usage(record_result.get("usage"))
    static_usage = _merge_usage(round_static_usage_items)
    dynamic_rerank_usage = _merge_usage(rerank_usage_items)
    replay_usage = _merge_usage(replay_usage_items)
    total_usage = _merge_usage([record_usage, initial_static_usage, static_usage, dynamic_rerank_usage, replay_usage])

    return relativize_payload({
        "instance_id": str(record_result.get("instance_id") or dynamic_summary.get("instance_id") or sample_path.name),
        "sample_dir": str(sample_path),
        "record": {
            "exists": bool(record_result),
            "status": record_result.get("status"),
            "baseline_success": bool(record_result.get("baseline_success")),
            "success_gate_metric": record_result.get("success_gate_metric") or record_eval.get("success_gate_metric"),
            "eval_metrics": record_result.get("eval_metrics") or record_eval,
            "usage": record_usage,
            "time_seconds": record_result.get("record_time_seconds"),
            "errors": record_result.get("errors") or [],
        },
        "dynamic": {
            "exists": bool(dynamic_summary),
            "status": dynamic_summary.get("status"),
            "static_backend": dynamic_summary.get("static_backend") or static_backend,
            "final_success": bool(dynamic_summary.get("final_success")),
            "stopped_reason": dynamic_summary.get("stopped_reason"),
            "round_count": _safe_int(dynamic_summary.get("round_count")),
            "baseline_eval_metrics": dynamic_summary.get("baseline_eval_metrics"),
            "initial_static_dir": initial_static_dir,
            "initial_static_usage": initial_static_usage,
            "round_static_usage": static_usage,
            "dynamic_rerank_usage": dynamic_rerank_usage,
        },
        "replay": {
            "attempted": bool(replay_rounds),
            "successful_round_name": successful_round_name,
            "final_eval_metrics": final_replay_eval_metrics,
            "round_count": len(replay_rounds),
            "usage": replay_usage,
            "rounds": replay_rounds,
        },
        "usage": {
            "record": record_usage,
            "initial_static": initial_static_usage,
            "round_static": static_usage,
            "dynamic_rerank": dynamic_rerank_usage,
            "replay": replay_usage,
            "total": total_usage,
        },
    })


def build_result_summary(
    record_root: str | Path,
    *,
    static_backend: str = "chief",
    instance_ids: list[str] | None = None,
    dynamic_root_name: str = "dynamic",
) -> dict[str, Any]:
    root = Path(record_root).resolve()
    selected_ids = {str(item) for item in instance_ids} if instance_ids else None

    sample_dirs: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if selected_ids is not None and child.name not in selected_ids:
            continue
        if (child / "record").exists():
            sample_dirs.append(child)

    rows = [
        summarize_sample_dir(
            sample_dir,
            static_backend=static_backend,
            dynamic_root_name=dynamic_root_name,
        )
        for sample_dir in sample_dirs
    ]

    record_usage_items = [row.get("usage", {}).get("record", {}) for row in rows if isinstance(row, dict)]
    initial_static_usage_items = [row.get("usage", {}).get("initial_static", {}) for row in rows if isinstance(row, dict)]
    round_static_usage_items = [row.get("usage", {}).get("round_static", {}) for row in rows if isinstance(row, dict)]
    dynamic_rerank_usage_items = [row.get("usage", {}).get("dynamic_rerank", {}) for row in rows if isinstance(row, dict)]
    replay_usage_items = [row.get("usage", {}).get("replay", {}) for row in rows if isinstance(row, dict)]
    total_usage_items = [row.get("usage", {}).get("total", {}) for row in rows if isinstance(row, dict)]

    counts = {
        "total": len(rows),
        "record_exists": sum(1 for row in rows if bool((row.get("record") or {}).get("exists"))),
        "baseline_success": sum(1 for row in rows if bool((row.get("record") or {}).get("baseline_success"))),
        "dynamic_exists": sum(1 for row in rows if bool((row.get("dynamic") or {}).get("exists"))),
        "final_success": sum(1 for row in rows if bool((row.get("dynamic") or {}).get("final_success"))),
        "replay_attempted": sum(1 for row in rows if bool((row.get("replay") or {}).get("attempted"))),
    }

    return relativize_payload({
        "record_root": str(root),
        "static_backend": normalize_static_backend(static_backend),
        "dynamic_root_name": str(dynamic_root_name or "dynamic").strip() or "dynamic",
        "tracked_cost_scope": "full_pipeline",
        "counts": counts,
        "usage_totals": {
            "record": _merge_usage(record_usage_items),
            "initial_static": _merge_usage(initial_static_usage_items),
            "round_static": _merge_usage(round_static_usage_items),
            "dynamic_rerank": _merge_usage(dynamic_rerank_usage_items),
            "replay": _merge_usage(replay_usage_items),
            "overall": _merge_usage(total_usage_items),
        },
        "usage_averages": {
            "record_cost": round(
                _safe_float(_merge_usage(record_usage_items).get("cost($)")) / max(1, len(rows)),
                5,
            ),
            "initial_static_cost": round(
                _safe_float(_merge_usage(initial_static_usage_items).get("cost($)")) / max(1, len(rows)),
                5,
            ),
            "round_static_cost": round(
                _safe_float(_merge_usage(round_static_usage_items).get("cost($)")) / max(1, len(rows)),
                5,
            ),
            "dynamic_rerank_cost": round(
                _safe_float(_merge_usage(dynamic_rerank_usage_items).get("cost($)")) / max(1, len(rows)),
                5,
            ),
            "replay_cost": round(
                _safe_float(_merge_usage(replay_usage_items).get("cost($)")) / max(1, len(rows)),
                5,
            ),
            "overall_cost": round(
                _safe_float(_merge_usage(total_usage_items).get("cost($)")) / max(1, len(rows)),
                5,
            ),
        },
        "results": rows,
    })


def write_result_summary(
    record_root: str | Path,
    *,
    static_backend: str = "chief",
    instance_ids: list[str] | None = None,
    dynamic_root_name: str = "dynamic",
    output_path: str | Path | None = None,
) -> Path:
    root = Path(record_root).resolve()
    if output_path is None:
        filename = "locagent_result_summary.json" if static_backend == "chief" else f"locagent_result_summary_{static_backend}.json"
        path = root / filename
    else:
        path = Path(output_path).resolve()
    payload = build_result_summary(
        root,
        static_backend=static_backend,
        instance_ids=instance_ids,
        dynamic_root_name=dynamic_root_name,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(relativize_payload(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return path
