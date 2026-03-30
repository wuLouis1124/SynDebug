from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List


def _load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _candidate_by_step(chief_result: Dict[str, Any], step_id: int) -> Dict[str, Any]:
    candidates = ((chief_result.get("step5") or {}).get("candidate_error_steps") or [])
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("step_id") == step_id:
            return candidate
    return {}


def _select_step6_plan(chief_result: Dict[str, Any], step_id: int) -> Dict[str, Any]:
    final_pred = chief_result.get("final_pred") or {}
    plans = final_pred.get("injection_plans") or []
    if isinstance(plans, list):
        for plan in plans:
            if isinstance(plan, dict) and plan.get("step_id") == step_id:
                return plan
    return {}


def _textify_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [str(item).strip() for item in content if str(item).strip()]
        return "\n".join(parts).strip()
    if content is None:
        return ""
    return str(content).strip()


def _compact_inline_text(text: Any, limit: int = 320) -> str:
    value = _textify_content(text)
    value = re.sub(r"\s+", " ", value).strip()
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."


def _load_semantic_history(path: str | Path) -> List[Dict[str, Any]]:
    payload = _load_json(path)
    history = payload.get("history")
    return history if isinstance(history, list) else []


def _build_context_window(semantic_history_path: str | Path, step_id: int, window: int = 2) -> List[Dict[str, Any]]:
    history = _load_semantic_history(semantic_history_path)
    target_index = None
    for idx, row in enumerate(history):
        if isinstance(row, dict) and row.get("step_idx") == step_id:
            target_index = idx
            break
    if target_index is None:
        return []

    start = max(0, target_index - window)
    end = min(len(history), target_index + window + 1)
    out: List[Dict[str, Any]] = []
    for idx in range(start, end):
        row = history[idx]
        raw_content = _textify_content(row.get("content"))
        out.append(
            {
                "idx": idx,
                "step_idx": row.get("step_idx"),
                "name": row.get("role") or "SWEAgent",
                "content": raw_content,
                "content_summary": _compact_inline_text(raw_content, 220),
                "is_failed": row.get("step_idx") == step_id,
            }
        )
    return out


def _candidate_types(candidate: Dict[str, Any]) -> List[str]:
    raw = candidate.get("candidate_type")
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    return []


def _fallback_reason(candidate: Dict[str, Any], mapped_plan: Dict[str, Any]) -> str:
    candidate_types = _candidate_types(candidate)
    loop_issue = candidate.get("loop_issue") or {}
    data_issue = candidate.get("data_issue") or {}
    irrecoverable = candidate.get("irrecoverability_issue") or {}
    impact = candidate.get("impact") or {}
    parts: List[str] = []
    if candidate_types:
        parts.append(f"candidate_types={candidate_types}")
    if loop_issue.get("is_in_loop"):
        parts.append(f"loop={loop_issue.get('loop_role')}:{loop_issue.get('loop_group_id')}")
    if data_issue.get("has_issue"):
        parts.append(data_issue.get("explanation") or data_issue.get("data_item") or "data issue")
    if irrecoverable.get("is_irrecoverable"):
        parts.append(irrecoverable.get("reason") or "hard to recover after this step")
    affected = impact.get("affected_steps") if isinstance(impact.get("affected_steps"), list) else []
    if affected:
        parts.append(f"affected_steps={affected}")
    source = mapped_plan.get("message_source")
    if source:
        parts.append(f"message_source={source}")
    if not parts:
        parts.append("CHIEF identified this step as a high-leverage intervention point.")
    return " | ".join(str(part).strip() for part in parts if str(part).strip())


def _fallback_trial_context(chief_result: Dict[str, Any], candidate: Dict[str, Any], context_window: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    question = str(chief_result.get("question") or "").strip()
    if question:
        parts.append(f"Original task: {question}")
    info = candidate.get("information") or {}
    if info.get("input"):
        parts.append(f"Candidate input: {_compact_inline_text(info.get('input'), 220)}")
    if info.get("output"):
        parts.append(f"Candidate output: {_compact_inline_text(info.get('output'), 220)}")
    if context_window:
        parts.append(f"Local replay window covers semantic steps {context_window[0]['idx']} to {context_window[-1]['idx']}.")
    return "\n".join(parts)


def _fallback_trial_plan(candidate: Dict[str, Any], selected_plan: Dict[str, Any]) -> List[str]:
    steps: List[str] = []
    candidate_types = _candidate_types(candidate)
    if candidate_types:
        steps.append(f"Candidate types: {candidate_types}")
    objective = str(selected_plan.get("objective") or "").strip()
    if objective:
        steps.append(objective)
    if not steps:
        steps.append("Provide the standard successful result that this step should have produced.")
    return steps


def _fallback_trial_execution(candidate: Dict[str, Any], context_window: List[Dict[str, Any]]) -> str:
    if context_window:
        last = context_window[-1]
        return f"Replay target is semantic step {last.get('idx')} ({last.get('name')}) with summarized content: {last.get('content_summary')}"
    info = candidate.get("information") or {}
    return f"Candidate executed with input={_compact_inline_text(info.get('input'), 180)} and output={_compact_inline_text(info.get('output'), 180)}."


def _fallback_trial_progress(candidate: Dict[str, Any]) -> Dict[str, Any]:
    impact = candidate.get("impact") or {}
    step_id = candidate.get("step_id")
    downstream = impact.get("affected_steps") if isinstance(impact.get("affected_steps"), list) else []
    partially = [f"candidate-step-{step_id}"] if step_id is not None else []
    unfulfilled = [f"affected-step-{value}" for value in downstream]
    return {
        "fully_fulfilled_plan_steps": [],
        "partially_fulfilled_plan_steps": partially,
        "unfulfilled_plan_steps": unfulfilled,
    }


def _fallback_trial_reflection(candidate: Dict[str, Any], selected_plan: Dict[str, Any]) -> str:
    candidate_types = _candidate_types(candidate)
    if candidate_types:
        return f"This step is a high-value oracle target because it matches {candidate_types} and can change the downstream branch if corrected."
    expected_effect = str(selected_plan.get("expected_effect") or "").strip()
    if expected_effect:
        return expected_effect
    return "This step should be corrected directly instead of re-explaining the broader trajectory."


def _fallback_trial_overall_summary(candidate: Dict[str, Any], mapped_plan: Dict[str, Any]) -> str:
    return json.dumps(
        {
            "candidate_step": candidate.get("step_id"),
            "candidate_type": _candidate_types(candidate),
            "message_source": mapped_plan.get("message_source"),
            "confidence": candidate.get("confidence"),
        },
        ensure_ascii=False,
    )


def build_trial_compatible(*, chief_result: Dict[str, Any], mapped_plan: Dict[str, Any], semantic_history_path: str | Path, plan_index: int = 0, model: str | None = None, api_base: str | None = None, api_key: str | None = None) -> Dict[str, Any]:
    _ = model
    _ = api_base
    _ = api_key

    step_id = mapped_plan.get("chief_step_id")
    if not isinstance(step_id, int):
        raise ValueError(f"Invalid mapped CHIEF step id: {step_id}")

    candidate = _candidate_by_step(chief_result, step_id)
    selected_plan = _select_step6_plan(chief_result, step_id)
    source_name = mapped_plan.get("message_source") or "SWEAgent"
    context_window = _build_context_window(semantic_history_path, step_id)

    return {
        "trial_index": plan_index,
        "source": "chief_step6_adapter_swe",
        "candidate_step_id": step_id,
        "mistake_step_index": step_id,
        "mistake_step_timestamp": None,
        "mistake_agent": source_name,
        "mistake_reason": _fallback_reason(candidate, mapped_plan),
        "candidate_type": _candidate_types(candidate),
        "trial_context": _fallback_trial_context(chief_result, candidate, context_window),
        "trial_plan": _fallback_trial_plan(candidate, selected_plan),
        "trial_execution": _fallback_trial_execution(candidate, context_window),
        "trial_progress": _fallback_trial_progress(candidate),
        "trial_reflection": _fallback_trial_reflection(candidate, selected_plan),
        "trial_overall_summary": _fallback_trial_overall_summary(candidate, mapped_plan),
        "context_window": context_window,
        "candidate_node": candidate,
        "problem": chief_result.get("question") or "",
        "ground_truth": chief_result.get("ground_truth") or "",
        "mapped_plan": mapped_plan,
        "selected_step6_plan": selected_plan,
        "semantic_generation": {
            "_ok": True,
            "_source": "deterministic_adapter",
            "_model": None,
            "_error": None,
        },
    }