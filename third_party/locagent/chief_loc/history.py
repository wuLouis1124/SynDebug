from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .dataset import derive_ground_truth


def _coerce_content(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                text = str(item.get("text") or item.get("content") or "").strip()
                if text:
                    parts.append(text)
            else:
                text = str(item or "").strip()
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()
    if value is None:
        return ""
    return str(value).strip()


def _extract_tool_names(message: dict[str, Any]) -> list[str]:
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return []
    names: list[str] = []
    for item in tool_calls:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        if isinstance(function, dict):
            name = str(function.get("name") or "").strip()
            if name:
                names.append(name)
    return names


def build_runtime_semantic_history(
    *,
    instance: dict[str, Any],
    record_output: dict[str, Any],
    traj_payload: dict[str, Any] | None,
    output_path: str | Path | None = None,
    primary_traj_index: int = 0,
) -> dict[str, Any]:
    trajs = []
    if isinstance(traj_payload, dict):
        trajs = traj_payload.get("trajs") or []
    primary_traj = None
    if isinstance(trajs, list) and 0 <= primary_traj_index < len(trajs):
        primary_traj = trajs[primary_traj_index]

    messages = []
    if isinstance(primary_traj, dict):
        raw_messages = primary_traj.get("messages")
        if isinstance(raw_messages, list):
            messages = raw_messages

    history_steps: list[dict[str, Any]] = []
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        history_steps.append(
            {
                "step_idx": idx,
                "role": str(message.get("role") or "unknown"),
                "name": str(message.get("name") or ""),
                "content": _coerce_content(message.get("content")),
                "tool_names": _extract_tool_names(message),
                "tool_call_id": message.get("tool_call_id"),
                "models_usage": message.get("models_usage"),
                "created_at": message.get("created_at"),
            }
        )

    payload = {
        "instance_id": instance.get("instance_id"),
        "repo": instance.get("repo"),
        "base_commit": instance.get("base_commit"),
        "problem_statement": instance.get("problem_statement"),
        "ground_truth": derive_ground_truth(instance),
        "found_files": record_output.get("found_files") or [],
        "found_modules": record_output.get("found_modules") or [],
        "found_entities": record_output.get("found_entities") or [],
        "primary_traj_index": primary_traj_index,
        "num_trajs": len(trajs) if isinstance(trajs, list) else 0,
        "record_usage": (primary_traj or {}).get("usage") if isinstance(primary_traj, dict) else None,
        "record_time_seconds": (primary_traj or {}).get("time") if isinstance(primary_traj, dict) else None,
        "history": history_steps,
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
