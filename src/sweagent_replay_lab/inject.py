from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .utils import ensure_dir, stable_hash, to_jsonable, utcnow_iso


@dataclass
class InjectionConfig:
    inject_mode: str = "append_user_message"
    inject_text: str = (
        "[INJECT] Please be extra careful and re-check file paths before editing."
    )
    rewrite_text: str = ""
    interactive: bool = False


def _append_message(messages: list[Any], role: str, content: str) -> None:
    messages.append({"role": role, "content": content})


def _get_message_content(message: Any) -> str:
    if isinstance(message, dict):
        content = message.get("content")
        return "" if content is None else str(content)
    if hasattr(message, "content"):
        content = getattr(message, "content")
        return "" if content is None else str(content)
    return ""


def _set_message_content(message: Any, content: str) -> bool:
    if isinstance(message, dict):
        message["content"] = content
        return True
    if hasattr(message, "content"):
        setattr(message, "content", content)
        return True
    return False


def _apply_patch_messages_in_place(messages: list[Any], patch: dict[str, Any]) -> None:
    mode = str(patch.get("mode") or "").strip()
    payload = patch.get("payload")
    if not mode:
        return
    if mode == "append_user_message":
        _append_message(messages, "user", str(payload or ""))
        return
    if mode == "append_system_message":
        _append_message(messages, "system", str(payload or ""))
        return
    if mode == "replace_messages":
        if isinstance(payload, list):
            messages.clear()
            messages.extend(payload)
            return
        raise ValueError("replace_messages payload must be a list")
    raise ValueError(f"Unsupported inject patch mode: {mode}")


def _write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, ensure_ascii=False, indent=2)


def perform_injection(
    *,
    messages: list[Any],
    config: InjectionConfig,
    replay_dir: Path,
    step_idx: int,
) -> tuple[list[Any], dict[str, Any]]:
    """
    Apply the configured injection at the target step.

    The injection happens immediately before the model call, as required.
    """
    replay_dir = ensure_dir(replay_dir)
    original_messages = copy.deepcopy(messages)
    patched_messages = messages
    report: dict[str, Any] = {
        "step_idx": step_idx,
        "time": utcnow_iso(),
        "inject_mode": config.inject_mode,
        "inject_text": config.inject_text,
        "rewrite_text": config.rewrite_text,
        "interactive": config.interactive,
        "default_injection_applied": False,
        "patch_applied": False,
        "patch_mode": None,
        "history_rewrite_applied": False,
        "input_replace_applied": False,
        "history_target_index": None,
        "input_target_index": None,
        "history_before_hash": None,
        "history_after_hash": None,
        "input_before_hash": None,
        "input_after_hash": None,
    }

    inject_request_path = replay_dir / "inject_request.json"
    inject_patch_path = replay_dir / "inject_patch.json"

    if config.interactive:
        _write_json(
            inject_request_path,
            {
                "step_idx": step_idx,
                "messages": original_messages,
                "note": "Edit inject_patch.json then continue.",
            },
        )
        if not inject_patch_path.exists():
            try:
                input(
                    f"[sweagent-replay-lab] Injection step {step_idx} reached. "
                    f"Edit {inject_patch_path} then press Enter to continue..."
                )
            except EOFError:
                # Non-interactive environment: proceed without a patch file.
                pass

    patch_payload: dict[str, Any] | None = None
    if inject_patch_path.exists():
        with inject_patch_path.open("r", encoding="utf-8") as f:
            patch_payload = json.load(f)

    # Apply default injection first so that patch files can override/extend.
    if config.inject_mode == "append_user_message":
        _append_message(patched_messages, "user", config.inject_text)
        report["default_injection_applied"] = True
    elif config.inject_mode == "append_system_message":
        _append_message(patched_messages, "system", config.inject_text)
        report["default_injection_applied"] = True
    elif config.inject_mode == "rewrite_prev_and_replace_input":
        if len(patched_messages) < 2:
            raise ValueError(
                "inject_mode=rewrite_prev_and_replace_input requires at least 2 messages."
            )
        rewrite_text = str(config.rewrite_text or "").strip()
        if not rewrite_text:
            raise ValueError(
                "inject_mode=rewrite_prev_and_replace_input requires non-empty rewrite_text."
            )

        history_target_index = len(patched_messages) - 2
        input_target_index = len(patched_messages) - 1
        history_msg = patched_messages[history_target_index]
        input_msg = patched_messages[input_target_index]

        history_before = _get_message_content(history_msg)
        input_before = _get_message_content(input_msg)

        if not _set_message_content(history_msg, rewrite_text):
            raise ValueError(
                "Failed to rewrite messages[-2]: unsupported message content structure."
            )
        if not _set_message_content(input_msg, str(config.inject_text or "")):
            raise ValueError(
                "Failed to replace messages[-1]: unsupported message content structure."
            )

        history_after = _get_message_content(history_msg)
        input_after = _get_message_content(input_msg)
        report["default_injection_applied"] = True
        report["history_rewrite_applied"] = history_before != history_after
        report["input_replace_applied"] = input_before != input_after
        report["history_target_index"] = history_target_index
        report["input_target_index"] = input_target_index
        report["history_before_hash"] = stable_hash(history_before)
        report["history_after_hash"] = stable_hash(history_after)
        report["input_before_hash"] = stable_hash(input_before)
        report["input_after_hash"] = stable_hash(input_after)
    elif config.inject_mode == "none":
        pass
    else:
        raise ValueError(f"Unsupported inject mode: {config.inject_mode}")

    if patch_payload:
        _apply_patch_messages_in_place(patched_messages, patch_payload)
        report["patch_applied"] = True
        report["patch_mode"] = patch_payload.get("mode")

    report["original_message_count"] = len(original_messages)
    report["patched_message_count"] = len(patched_messages)
    report["message_count_unchanged"] = len(original_messages) == len(patched_messages)
    return patched_messages, report
