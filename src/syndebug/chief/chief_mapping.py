from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def _load_json(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_llm_step_map(path: str | Path) -> Dict[int, Dict[str, Any]]:
    path = Path(path)
    mapping: Dict[int, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            step_idx = row.get("step_idx")
            if isinstance(step_idx, int):
                mapping[step_idx] = row
    return mapping


def load_runtime_semantic_history(path: str | Path) -> List[Dict[str, Any]]:
    obj = _load_json(path)
    history = obj.get("history")
    return history if isinstance(history, list) else []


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


def extract_groupchat_steps(history_json_path: str | Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for msg_index, item in enumerate(_current_session_messages(history_json_path)):
        inner = (item or {}).get("message", {})
        if inner.get("type") != "GroupChatAgentResponse":
            continue
        response = inner.get("response", {}) or {}
        chat = response.get("chat_message", {}) or {}
        out.append(
            {
                "history_index": msg_index,
                "groupchat_step_index": len(out),
                "timestamp": item.get("timestamp"),
                "name": inner.get("name") or chat.get("source"),
                "content": chat.get("content"),
                "message": inner,
                "item": item,
                "chat_message": chat,
            }
        )
    return out


def _locate_history_message(history_json_path: str | Path, timestamp: int | None) -> Dict[str, Any] | None:
    if timestamp is None:
        return None
    for msg_index, item in enumerate(_current_session_messages(history_json_path)):
        if item.get("timestamp") != timestamp:
            continue
        inner = (item or {}).get("message", {})
        response = inner.get("response", {}) or {}
        chat = response.get("chat_message", {}) or {}
        return {
            "history_index": msg_index,
            "timestamp": timestamp,
            "item": item,
            "message": inner,
            "chat_message": chat,
            "name": inner.get("name") or chat.get("source"),
            "content": chat.get("content"),
        }
    return None


def _map_via_runtime_history(
    *,
    chief_step_id: int,
    runtime_history_path: str | Path,
    history_json_path: str | Path,
) -> Dict[str, Any]:
    runtime_history = load_runtime_semantic_history(runtime_history_path)
    step_row = next(
        (
            row
            for row in runtime_history
            if isinstance(row, dict) and row.get("step_idx") == chief_step_id
        ),
        None,
    )
    if step_row is None:
        raise KeyError(f"No runtime semantic history entry for CHIEF step {chief_step_id}")

    runtime_timestamp = step_row.get("runtimetimestamp")
    if not isinstance(runtime_timestamp, int):
        raise ValueError(f"Invalid runtimetimestamp for CHIEF step {chief_step_id}: {runtime_timestamp}")

    groupchat_steps = extract_groupchat_steps(history_json_path)
    exact_step = next((s for s in groupchat_steps if s.get("timestamp") == runtime_timestamp), None)
    history_msg = _locate_history_message(history_json_path, runtime_timestamp)
    runtime_step_idx = exact_step.get("groupchat_step_index") if exact_step else chief_step_id
    prev_step = None
    if isinstance(runtime_step_idx, int) and runtime_step_idx > 0 and runtime_step_idx - 1 < len(groupchat_steps):
        prev_step = groupchat_steps[runtime_step_idx - 1]

    return {
        "chief_step_id": chief_step_id,
        "llm_step_idx": None,
        "runtime_step_idx": runtime_step_idx,
        "runtime_timestamp": runtime_timestamp,
        "runtime_ts_prev": prev_step.get("timestamp") if isinstance(prev_step, dict) else None,
        "message_type": (history_msg or {}).get("message", {}).get("type") if history_msg else None,
        "message_source": (history_msg or {}).get("name") if history_msg else None,
        "message_locator": {
            "history_index": (history_msg or {}).get("history_index") if history_msg else None,
            "groupchat_step_index": runtime_step_idx,
            "matched_exact_timestamp": bool(exact_step and exact_step.get("timestamp") == runtime_timestamp),
        },
        "message": history_msg,
        "mapping_row": {
            "step_idx": chief_step_id,
            "runtimetimestamp": runtime_timestamp,
        },
    }


def map_plan_to_runtime(
    *,
    plan: Dict[str, Any],
    llm_step_map_path: str | Path | None,
    history_json_path: str | Path,
    runtime_history_path: str | Path | None = None,
) -> Dict[str, Any]:
    chief_step_id = plan.get("step_id")
    if not isinstance(chief_step_id, int):
        raise ValueError(f"Invalid CHIEF step id: {chief_step_id}")

    if runtime_history_path is not None:
        runtime_history_path = Path(runtime_history_path)
        if runtime_history_path.exists():
            return _map_via_runtime_history(
                chief_step_id=chief_step_id,
                runtime_history_path=runtime_history_path,
                history_json_path=history_json_path,
            )

    if llm_step_map_path is None:
        raise KeyError(f"No runtime semantic history and no llm_step_map fallback for CHIEF step {chief_step_id}")

    llm_map = load_llm_step_map(llm_step_map_path)
    if chief_step_id not in llm_map:
        raise KeyError(f"No llm_step_map entry for CHIEF step {chief_step_id}")

    map_row = llm_map[chief_step_id]
    runtime_ts_next = map_row.get("runtime_ts_next")
    runtime_ts_prev = map_row.get("runtime_ts_prev")

    groupchat_steps = extract_groupchat_steps(history_json_path)
    exact_step = next((s for s in groupchat_steps if s.get("timestamp") == runtime_ts_next), None)
    if exact_step is None and runtime_ts_prev is not None:
        exact_step = next((s for s in groupchat_steps if s.get("timestamp") == runtime_ts_prev), None)
    if exact_step is None:
        earlier = [s for s in groupchat_steps if isinstance(s.get("timestamp"), int) and runtime_ts_next is not None and s["timestamp"] <= runtime_ts_next]
        if earlier:
            exact_step = earlier[-1]
    if exact_step is None:
        later = [s for s in groupchat_steps if isinstance(s.get("timestamp"), int) and runtime_ts_next is not None and s["timestamp"] >= runtime_ts_next]
        if later:
            exact_step = later[0]

    history_msg = _locate_history_message(history_json_path, runtime_ts_next)
    if history_msg is None and exact_step is not None:
        history_msg = {
            "history_index": exact_step.get("history_index"),
            "timestamp": exact_step.get("timestamp"),
            "item": exact_step.get("item"),
            "message": exact_step.get("message"),
            "chat_message": exact_step.get("chat_message"),
            "name": exact_step.get("name"),
            "content": exact_step.get("content"),
        }

    return {
        "chief_step_id": chief_step_id,
        "llm_step_idx": chief_step_id,
        "runtime_step_idx": exact_step.get("groupchat_step_index") if exact_step else None,
        "runtime_timestamp": runtime_ts_next,
        "runtime_ts_prev": runtime_ts_prev,
        "message_type": (history_msg or {}).get("message", {}).get("type") if history_msg else None,
        "message_source": (history_msg or {}).get("name") if history_msg else None,
        "message_locator": {
            "history_index": (history_msg or {}).get("history_index") if history_msg else None,
            "groupchat_step_index": exact_step.get("groupchat_step_index") if exact_step else None,
            "matched_exact_timestamp": bool(exact_step and exact_step.get("timestamp") == runtime_ts_next),
        },
        "message": history_msg,
        "mapping_row": map_row,
    }
