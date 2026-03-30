from __future__ import annotations

import json
import re
from typing import Any


STEP6_MAX_MESSAGE_CHARS = 1200
STEP6_MAX_LOCAL_ROWS = 5
STEP6_MAX_FAILURE_ITEMS = 5
STEP6_MAX_CANDIDATES = 6


def _compact_text(value: Any, limit: int = STEP6_MAX_MESSAGE_CHARS) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 15)].rstrip() + "\n...[truncated]"


def _normalize_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        value = raw.strip()
        return [value] if value else []
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        value = str(item).strip()
        if value:
            out.append(value)
    return out


def _candidate_type(candidate: dict[str, Any]) -> str:
    types = _normalize_list(candidate.get("candidate_type"))
    if not types:
        return "branch_control"
    priority = [
        "ranking_correction",
        "entity_disambiguation",
        "evidence_consolidation",
        "premature_finalization",
        "scope_expansion",
        "scope_refinement",
        "wrong_information",
        "recovery_suppression",
        "bad_loop_entry",
        "branch_control",
    ]
    for item in priority:
        if item in types:
            return item
    return types[0]


def _context_rows(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    rows = candidate.get("context_window")
    if not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    for row in rows[-STEP6_MAX_LOCAL_ROWS:]:
        if not isinstance(row, dict):
            continue
        out.append(
            {
                "step_id": row.get("step_id"),
                "message": row.get("message"),
                "role": row.get("role"),
                "content": _compact_text(row.get("content"), 700),
            }
        )
    return out


def _candidate_pool_snapshot(localized_candidates: list[dict[str, Any]], *, use_type_guidance: bool = True) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for candidate in localized_candidates[:STEP6_MAX_CANDIDATES]:
        if not isinstance(candidate, dict):
            continue
        information = candidate.get("information") if isinstance(candidate.get("information"), dict) else {}
        impact = candidate.get("impact") if isinstance(candidate.get("impact"), dict) else {}
        out.append(
            {
                "step_id": candidate.get("step_id"),
                "message": candidate.get("message"),
                "candidate_type": _normalize_list(candidate.get("candidate_type")) if use_type_guidance else [],
                "primary_candidate_type": _candidate_type(candidate) if use_type_guidance else None,
                "confidence": candidate.get("confidence"),
                "impact_explanation": _compact_text(impact.get("explanation"), 240),
                "input_excerpt": _compact_text(information.get("input"), 240),
                "output_excerpt": _compact_text(information.get("output"), 240),
            }
        )
    return out


def _failure_memory_digest(failure_memory: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(failure_memory, dict):
        return {}
    items = failure_memory.get("items")
    rows: list[dict[str, Any]] = []
    if isinstance(items, list):
        for item in items[-STEP6_MAX_FAILURE_ITEMS:]:
            if not isinstance(item, dict):
                continue
            rows.append(
                {
                    "selected_primary_step": item.get("selected_primary_step"),
                    "selected_primary_message": item.get("selected_primary_message"),
                    "replay_success": bool(item.get("replay_success")),
                    "replay_eval_metrics": item.get("replay_eval_metrics"),
                }
            )
    out: dict[str, Any] = {}
    if rows:
        out["recent_failed_attempts"] = rows
    derived = failure_memory.get("derived_constraints")
    if isinstance(derived, dict):
        out["derived_constraints"] = {
            "negative_constraints": _normalize_list(derived.get("negative_constraints"))[:STEP6_MAX_FAILURE_ITEMS],
            "positive_requirements": _normalize_list(derived.get("positive_requirements"))[:STEP6_MAX_FAILURE_ITEMS],
        }
    step6_strategy = failure_memory.get("step6_strategy")
    if isinstance(step6_strategy, dict):
        out["step6_strategy"] = {
            "mode": str(step6_strategy.get("mode") or "").strip(),
            "reason": str(step6_strategy.get("reason") or "").strip(),
            "success_gate_metric": str(step6_strategy.get("success_gate_metric") or "").strip(),
            "paired_hit_at_k_metric": str(step6_strategy.get("paired_hit_at_k_metric") or "").strip(),
            "baseline_eval_metrics": step6_strategy.get("baseline_eval_metrics"),
            "latest_eval_metrics": step6_strategy.get("latest_eval_metrics"),
        }
    return out


def _candidate_type_guidance(primary_type: str) -> list[str]:
    mapping = {
        "ranking_correction": [
            "Assume the candidate pool is already strong enough; the local oracle should fix the ranking criterion, not just ask for more search.",
            "Explicitly state which kinds of entities should move up and which should move down.",
        ],
        "entity_disambiguation": [
            "The key issue is to distinguish nearby entities that look similar but play different causal roles.",
            "Force the next reasoning step to compare direct bug-triggering entities against contextual or caller-only entities.",
        ],
        "evidence_consolidation": [
            "The evidence is fragmented across prior steps; the oracle should require an explicit synthesis before ranking.",
            "Do not ask for broad new search unless the current evidence is insufficient to compare candidates.",
        ],
        "premature_finalization": [
            "The local mistake is premature closure without a justified ordering of candidates.",
            "The oracle should reopen the decision, but only by naming the missing evidence needed to rank correctly.",
        ],
        "scope_expansion": [
            "The current working set is too narrow; the oracle should name the missing search direction and why it matters.",
            "Expansion must be targeted, not generic exploration.",
        ],
        "scope_refinement": [
            "The current working set is too broad; the oracle should prune distractors and define a narrower comparison set.",
            "Require a smaller, evidence-backed shortlist before final ranking.",
        ],
    }
    return mapping.get(
        primary_type,
        [
            "Produce a strict local correction for the chosen step, not generic workflow coaching.",
            "Prefer a branch-selection or ranking rule over abstract advice.",
        ],
    )


def _strategy_guidance(strategy_mode: str) -> list[str]:
    mapping = {
        "ranking_priority": [
            "This replay should behave as a reranking oracle, not a generic exploration nudge.",
            "Assume the relevant candidate pool may already contain the answer; force downstream reasoning to compare the strongest existing candidates and justify who should be top-1.",
            "Prefer ranking rules, disambiguation rules, and evidence-consolidation requirements over set expansion.",
        ],
        "expansion_priority": [
            "This replay should behave as a targeted expansion oracle because the current target layer is not even hit@k.",
            "Explicitly name which missing search direction, evidence source, or repository region should be brought into the working set.",
            "Expansion must be targeted and justified; do not produce broad 'search more' coaching.",
        ],
        "stabilize_success": [
            "The current direction is already successful at the gate metric; preserve the good branch and avoid needless search drift.",
            "Prefer a narrow stabilizing correction over any large expansion or reprioritization.",
        ],
    }
    return mapping.get(
        strategy_mode,
        [
            "Use the failure signal to choose between sharper reranking and targeted expansion.",
            "Do not fall back to generic anti-finish coaching.",
        ],
    )


def build_locagent_step6_context(
    *,
    question: str,
    target_candidate: dict[str, Any],
    localized_candidates: list[dict[str, Any]],
    failure_memory: dict[str, Any] | None = None,
    use_type_guidance: bool = True,
) -> dict[str, Any]:
    information = target_candidate.get("information") if isinstance(target_candidate.get("information"), dict) else {}
    impact = target_candidate.get("impact") if isinstance(target_candidate.get("impact"), dict) else {}
    primary_type = _candidate_type(target_candidate)
    failure_digest = _failure_memory_digest(failure_memory)
    step6_strategy = failure_digest.get("step6_strategy") if isinstance(failure_digest.get("step6_strategy"), dict) else {}
    strategy_mode = str(step6_strategy.get("mode") or "").strip() or "ranking_priority"
    return {
        "problem": str(question or "").strip(),
        "selected_candidate": {
            "step_id": target_candidate.get("step_id"),
            "message": target_candidate.get("message"),
            "candidate_type": _normalize_list(target_candidate.get("candidate_type")) if use_type_guidance else [],
            "primary_candidate_type": primary_type if use_type_guidance else None,
            "confidence": target_candidate.get("confidence"),
            "agent_in_step": _normalize_list(target_candidate.get("agent_in_step")),
            "original_direction_text": _compact_text(target_candidate.get("original_direction_text"), 600),
            "original_input_text": _compact_text(target_candidate.get("original_input_text"), 800),
            "impact_explanation": _compact_text(impact.get("explanation"), 320),
            "candidate_input_excerpt": _compact_text(information.get("input"), 320),
            "candidate_output_excerpt": _compact_text(information.get("output"), 320),
            "loop_issue": target_candidate.get("loop_issue", {}),
            "data_issue": target_candidate.get("data_issue", {}),
            "irrecoverability_issue": target_candidate.get("irrecoverability_issue", {}),
        },
        "local_context_rows": _context_rows(target_candidate),
        "candidate_pool_snapshot": _candidate_pool_snapshot(localized_candidates, use_type_guidance=use_type_guidance),
        "failure_memory_digest": failure_digest,
        "strategy_mode": strategy_mode,
        "strategy_reason": str(step6_strategy.get("reason") or "").strip(),
        "strategy_guidance": _strategy_guidance(strategy_mode),
        "type_guidance": _candidate_type_guidance(primary_type) if use_type_guidance else [],
    }


def build_locagent_step6_prompt(context: dict[str, Any]) -> str:
    return f"""You are generating a Step6 local oracle for a LocAgent replay trajectory.

You are NOT choosing the candidate step. The candidate step is already fixed.
Your job is to rewrite that chosen step into a stronger local oracle that materially changes downstream localization behavior.

This oracle must behave like a local correction, similar to a GAIA/SWE local oracle:
- diagnose the local mistake in the chosen step,
- supply a better ranking rule or branch-selection rule,
- state what to prioritize and what to deprioritize,
- name the missing evidence required before finish,
- define a concrete finish condition.

This is NOT generic workflow coaching.
Forbidden weak patterns:
- "do not finish yet"
- "inspect more"
- "check callers"
- "read the function body"
- "continue exploring"
- broad restatements of the issue without a local correction

Current oracle mode:
- strategy_mode = {context.get("strategy_mode")}
- strategy_reason = {context.get("strategy_reason")}

Mode-specific guidance:
{json.dumps(context.get("strategy_guidance") or [], ensure_ascii=False, indent=2)}

Important constraints:
- Use only prefix-local evidence from the selected candidate, its local context, the candidate pool snapshot, and failure memory.
- Do not reveal hidden benchmark labels or dump the full ground truth.
- The replacement must be strong enough to change ranking or branch choice, not just encourage caution.
- If strategy_mode is ranking_priority, explicitly behave like a reranking oracle.
- If strategy_mode is expansion_priority, explicitly behave like a targeted set-expansion oracle.
- If expansion is necessary, it must be targeted and justified.

Context:
{json.dumps(context, ensure_ascii=False, indent=2)}

Return strict JSON only with this schema:
{{
  "objective": "one-sentence purpose of this local correction",
  "local_mistake": "what the chosen step got locally wrong",
  "ranking_rule": "how downstream reasoning should rank or compare candidates after this correction",
  "prioritize": ["candidate/entity/file/module patterns that should move up"],
  "deprioritize": ["candidate/entity/file/module patterns that should move down"],
  "required_evidence": ["specific evidence that must be checked before finishing"],
  "finish_condition": "what must be true before the agent is allowed to finish",
  "replacement_text": "the exact replacement user message to inject before this step",
  "expected_effect": "how this should change later localization behavior",
  "confidence": 0.0
}}
"""
