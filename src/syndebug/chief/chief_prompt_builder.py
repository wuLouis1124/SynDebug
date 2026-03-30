from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List


VALID_CATEGORIES = {
    "branch_control",
    "wrong_information",
    "bad_loop_entry",
    "recovery_suppression",
}


def _normalize_candidate_types(raw: Any) -> List[str]:
    if isinstance(raw, str):
        value = raw.strip()
        return [value] if value else []
    if isinstance(raw, Iterable) and not isinstance(raw, (dict, bytes, bytearray)):
        out: List[str] = []
        for item in raw:
            value = str(item).strip()
            if value:
                out.append(value)
        return out
    return []


def _primary_category(trial_compatible: Dict[str, Any], mapped_plan: Dict[str, Any]) -> str:
    candidate_types = _normalize_candidate_types(trial_compatible.get("candidate_type"))
    for candidate_type in candidate_types:
        if candidate_type in VALID_CATEGORIES:
            return candidate_type

    source = str(mapped_plan.get("message_source") or "").lower()
    if "orchestrator" in source:
        return "branch_control"
    return "wrong_information"


def _map_suggestions(category: str, replacement_text: str) -> Dict[str, Any]:
    return {
        "category": category,
        "replacement_text": replacement_text,
    }


def _extract_replacement_text(chief_plan: Dict[str, Any]) -> str:
    replace_input_text = str(chief_plan.get("replace_input_text") or "").strip()
    if replace_input_text:
        return replace_input_text
    dbg_text = str(chief_plan.get("dbg_edit_as_input_text") or "").strip()
    if dbg_text:
        return dbg_text
    dbg_json = chief_plan.get("dbg_edit_as_input_json") or {}
    if isinstance(dbg_json, dict):
        content = str(dbg_json.get("content") or "").strip()
        if content:
            return content
    return ""


def build_replay_suggestion(
    *,
    chief_plan: Dict[str, Any],
    trial_compatible: Dict[str, Any],
    mapped_plan: Dict[str, Any],
    model: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
) -> Dict[str, Any]:
    _ = model
    _ = api_base
    _ = api_key

    runtime_step = mapped_plan.get("runtime_step_idx")
    if runtime_step is None:
        raise ValueError("runtime_step_idx missing from mapped_plan")

    category = _primary_category(trial_compatible, mapped_plan)
    replacement_text = _extract_replacement_text(chief_plan)
    if not replacement_text:
        raise ValueError("Selected CHIEF step6 plan does not contain replacement text")

    return {
        "trial_index": int(trial_compatible.get("trial_index", 0)),
        "step": int(runtime_step),
        "category": category,
        "replacement_text": replacement_text,
        "suggestions": _map_suggestions(category, replacement_text),
        "raw": chief_plan,
        "chief_step_id": mapped_plan.get("chief_step_id"),
        "runtime_timestamp": mapped_plan.get("runtime_timestamp"),
        "message_locator": mapped_plan.get("message_locator"),
        "intervention_generation": {
            "_ok": True,
            "_source": "chief_step6_direct",
            "selected_step6_plan": chief_plan,
            "trial_compatible_summary": {
                "mistake_step_index": trial_compatible.get("mistake_step_index"),
                "mistake_agent": trial_compatible.get("mistake_agent"),
                "candidate_type": trial_compatible.get("candidate_type"),
            },
        },
    }
