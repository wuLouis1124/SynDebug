from __future__ import annotations

import json
from typing import Any


_PROGRESS_LEDGER_MARKER = "To make progress on the request"
_COMPUTER_TERMINAL = "ComputerTerminal"
_CODER = "Coder"


def adapt_magentic_one_response(*, request_snapshot: dict[str, Any], response: Any) -> tuple[bool, str]:
    """Apply small runtime guardrails to common Magentic-One planning failures.

    Returns:
        (applied, reason)
    """

    response_text = _response_text(response)
    if not response_text:
        return False, ""

    if not _is_progress_ledger_prompt(request_snapshot):
        return False, ""

    rewritten, reason = _rewrite_progress_ledger(response_text)
    if not rewritten or rewritten == response_text:
        return False, ""

    if not _set_response_text(response, rewritten):
        return False, ""

    return True, reason


def _response_text(response: Any) -> str:
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content
    return ""


def _set_response_text(response: Any, value: str) -> bool:
    if not hasattr(response, "content"):
        return False
    try:
        response.content = value
        return True
    except Exception:
        return False


def _is_progress_ledger_prompt(request_snapshot: dict[str, Any]) -> bool:
    messages = request_snapshot.get("messages")
    if not isinstance(messages, list) or not messages:
        return False
    last = messages[-1]
    if not isinstance(last, dict):
        return False
    content = str(last.get("content") or "")
    return _PROGRESS_LEDGER_MARKER in content and '"next_speaker"' in content


def _rewrite_progress_ledger(raw_text: str) -> tuple[str | None, str]:
    payload = _extract_single_json(raw_text)
    if not isinstance(payload, dict):
        return None, ""

    next_speaker = _nested_answer(payload, "next_speaker")
    instruction = _nested_answer(payload, "instruction_or_question")
    if next_speaker != _COMPUTER_TERMINAL:
        return None, ""
    if not instruction or _contains_runnable_code_block(instruction):
        return None, ""

    normalized_instruction = " ".join(str(instruction).split())
    payload["next_speaker"]["answer"] = _CODER
    payload["next_speaker"]["reason"] = (
        "ComputerTerminal only executes literal ```python``` or ```sh``` blocks. "
        "Since the current instruction has no runnable code block, Coder must author the code first."
    )
    payload["instruction_or_question"]["answer"] = (
        "Write a minimal runnable ```python``` or ```sh``` block for ComputerTerminal that completes "
        "the following task exactly. Use any provided local file path directly, and prefer local files "
        "before web actions.\n\n"
        f"{normalized_instruction}"
    )
    payload["instruction_or_question"]["reason"] = (
        "Rewrite the terminal request into a code-authoring task first so the next step yields an executable artifact "
        "instead of another planning-only turn."
    )

    return json.dumps(payload, ensure_ascii=False), "rewrote_terminal_request_without_code_block"


def _nested_answer(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, dict):
        return ""
    answer = value.get("answer")
    return str(answer or "").strip()


def _contains_runnable_code_block(text: str) -> bool:
    lowered = str(text or "").lower()
    return "```python" in lowered or "```sh" in lowered


def _extract_single_json(text: str) -> dict[str, Any] | None:
    candidate = _extract_json_object_text(text)
    if not candidate:
        return None
    try:
        payload = json.loads(candidate)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _extract_json_object_text(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""

    start = raw.find("{")
    if start == -1:
        return ""

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(raw)):
        ch = raw[index]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            depth += 1
            continue
        if ch == "}":
            depth -= 1
            if depth == 0:
                return raw[start : index + 1].strip()
    return ""
