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


def _format_ground_truth(ground_truth: dict[str, list[str]]) -> str:
    def _section(title: str, items: list[str]) -> str:
        lines = [f"[{title}]"]
        if items:
            lines.extend(f"- {item}" for item in items)
        else:
            lines.append("- (none)")
        return "\n".join(lines)

    return "\n\n".join(
        [
            _section("GT_FILES", ground_truth.get("files", [])),
            _section("GT_MODULES", ground_truth.get("modules", [])),
            _section("GT_ENTITIES", ground_truth.get("entities", [])),
        ]
    ).strip()


def _format_tool_calls(message: dict[str, Any]) -> str:
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return ""

    rows: list[str] = []
    for item in tool_calls:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        if not isinstance(function, dict):
            continue
        name = str(function.get("name") or "").strip()
        if not name:
            continue
        arguments = str(function.get("arguments") or "").strip()
        if arguments:
            rows.append(f"- {name}({arguments})")
        else:
            rows.append(f"- {name}")
    if not rows:
        return ""
    return "[TOOL_CALLS]\n" + "\n".join(rows)


def _render_non_assistant_message(message: dict[str, Any]) -> str:
    role = str(message.get("role") or "unknown").strip().lower()
    text = _coerce_content(message.get("content"))
    if role == "system":
        return f"[SYSTEM]\n{text}".strip()
    if role == "user":
        return f"[USER]\n{text}".strip()
    if role == "tool":
        name = str(message.get("name") or "tool").strip() or "tool"
        return f"[TOOL: {name}]\n{text}".strip()
    return f"[{role.upper() or 'UNKNOWN'}]\n{text}".strip()


def _render_assistant_output(message: dict[str, Any]) -> str:
    sections: list[str] = []
    text = _coerce_content(message.get("content"))
    if text:
        sections.append(f"[ASSISTANT]\n{text}".strip())
    tool_calls_block = _format_tool_calls(message)
    if tool_calls_block:
        sections.append(tool_calls_block)
    return "\n\n".join(section for section in sections if section).strip()


def build_chief_history(
    *,
    traj_payload: dict[str, Any] | None,
    primary_traj_index: int = 0,
) -> list[dict[str, Any]]:
    trajs = (traj_payload or {}).get("trajs") or []
    if not isinstance(trajs, list) or not (0 <= primary_traj_index < len(trajs)):
        return []

    primary_traj = trajs[primary_traj_index]
    if not isinstance(primary_traj, dict):
        return []
    messages = primary_traj.get("messages") or []
    if not isinstance(messages, list):
        return []

    steps: list[dict[str, str]] = []
    pending_inputs: list[str] = []

    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        if role == "assistant":
            input_text = "\n\n".join(block for block in pending_inputs if block).strip() or "[NO_EXPLICIT_INPUT]"
            output_text = _render_assistant_output(message) or "[ASSISTANT]\n(no content)"
            steps.append(
                {
                    "step": f"step{len(steps)}",
                    "role": "LocAgent",
                    "message": idx,
                    "content": f"[INPUT]\n{input_text}\n\n[OUTPUT]\n{output_text}",
                }
            )
            pending_inputs = []
            continue

        rendered = _render_non_assistant_message(message)
        if rendered:
            pending_inputs.append(rendered)

    if steps and pending_inputs:
        trailing_context = "\n\n".join(block for block in pending_inputs if block).strip()
        if trailing_context:
            steps[-1]["content"] = (
                str(steps[-1].get("content") or "").rstrip()
                + "\n\n[POST_CONTEXT]\n"
                + trailing_context
            )
    elif pending_inputs:
        steps.append(
            {
                "step": "step0",
                "role": "LocAgent",
                "message": None,
                "content": f"[INPUT]\n" + "\n\n".join(pending_inputs).strip() + "\n\n[OUTPUT]\n[ASSISTANT]\n(no response)",
            }
        )

    return steps


def build_chief_compatible_log(
    *,
    instance: dict[str, Any],
    record_output: dict[str, Any],
    traj_payload: dict[str, Any] | None,
    output_path: str | Path | None = None,
    primary_traj_index: int = 0,
) -> dict[str, Any]:
    question = str(instance.get("problem_statement") or "").strip()
    ground_truth = derive_ground_truth(instance)
    history = build_chief_history(
        traj_payload=traj_payload,
        primary_traj_index=primary_traj_index,
    )

    payload = {
        "question": question,
        "ground_truth": _format_ground_truth(ground_truth),
        "history": history,
        "instance_id": instance.get("instance_id"),
        "repo": instance.get("repo"),
        "base_commit": instance.get("base_commit"),
        "found_files": record_output.get("found_files") or [],
        "found_modules": record_output.get("found_modules") or [],
        "found_entities": record_output.get("found_entities") or [],
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
