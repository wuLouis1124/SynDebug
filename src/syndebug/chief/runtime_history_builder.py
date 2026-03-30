from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List


def _load_json(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _current_session_messages(history_json_path: str | Path) -> List[Dict[str, Any]]:
    obj = _load_json(history_json_path)
    current = obj.get("current_session")
    history = obj.get("message_history", {})
    if isinstance(history, dict):
        if str(current) in history:
            session = history[str(current)]
            return session.get("messages", []) if isinstance(session, dict) else []
        if current in history:
            session = history[current]
            return session.get("messages", []) if isinstance(session, dict) else []
    if isinstance(obj, list):
        return obj
    return obj.get("messages", []) if isinstance(obj, dict) else []


def _coerce_content(content: Any) -> str:
    if isinstance(content, list):
        parts = [item for item in content if isinstance(item, str) and item.strip()]
        return "\n".join(parts).strip()
    if content is None:
        return ""
    return str(content).strip()


def _extract_question(text: str) -> str:
    if not text:
        return ""
    match = re.search(r"(?is)\nQuestion:\s*\n\s*(.+?)(?:\n\s*\n|\Z)", text)
    if match:
        return match.group(1).strip()
    return ""


def _find_question(messages: List[Dict[str, Any]]) -> str:
    for item in messages:
        inner = (item or {}).get("message", {}) or {}
        response = inner.get("response", {}) or {}
        chat = response.get("chat_message", {}) or {}
        content = _coerce_content(chat.get("content"))
        question = _extract_question(content)
        if question:
            return question
    return ""


def _load_runtime_step_extractor():
    from scripts.m1_trial_intervention_generator import extract_steps_from_history as extractor
    return extractor


def extract_runtime_semantic_steps(history_json_path: str | Path) -> List[Dict[str, Any]]:
    history_json_path = Path(history_json_path).resolve()
    runtime_step_extractor = _load_runtime_step_extractor()
    steps: List[Dict[str, Any]] = []
    for idx, step in enumerate(runtime_step_extractor("runtime", history_json_path)):
        timestamp = step.get("timestamp")
        if not isinstance(timestamp, int):
            continue
        steps.append(
            {
                "content": _coerce_content(step.get("content")),
                "role": str(step.get("name") or "Unknown").strip(),
                "step_idx": idx,
                "runtimetimestamp": timestamp,
            }
        )
    return steps


def build_runtime_semantic_log(
    *,
    history_json_path: str | Path,
    output_path: str | Path,
    ground_truth: str = "",
) -> Dict[str, Any]:
    history_json_path = Path(history_json_path).resolve()
    output_path = Path(output_path).resolve()
    messages = _current_session_messages(history_json_path)
    payload = {
        "question": _find_question(messages),
        "ground_truth": ground_truth or "",
        "history": extract_runtime_semantic_steps(history_json_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
