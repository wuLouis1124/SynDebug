from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from syndebug.chief.chief_swe_context_builder import build_swe_step6_context
from syndebug.chief.llm_utils import chat_once_json_detailed, make_openai_client


def _resolve_model_name(model: str | None = None) -> str:
    resolved = (
        model
        or os.getenv("CHIEF_STEP6_MODEL")
        or os.getenv("CHIEF_ORACLE_MODEL")
        or os.getenv("CHIEF_MODEL")
        or os.getenv("OPENAI_MODEL")
        or os.getenv("MODEL_NAME")
    )
    if not resolved or not str(resolved).strip():
        raise RuntimeError("Missing model for SWE-specific Step 6 plan generation")
    return str(resolved).strip()


def _failure_memory_digest(failure_memory: Dict[str, Any] | None) -> str:
    if not isinstance(failure_memory, dict) or not failure_memory:
        return ""
    return json.dumps(failure_memory, ensure_ascii=False, sort_keys=True)


def _candidate_rank_lookup(chief_result: Dict[str, Any]) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for idx, candidate in enumerate(((chief_result.get("step5") or {}).get("candidate_error_steps") or [])):
        if not isinstance(candidate, dict):
            continue
        step_id = candidate.get("step_id")
        if isinstance(step_id, int) and step_id not in out:
            out[step_id] = idx
    return out


def _sort_cached_plans(chief_result: Dict[str, Any]) -> None:
    final_pred = chief_result.get("final_pred") or {}
    plans = final_pred.get("injection_plans")
    if not isinstance(plans, list):
        return
    rank_lookup = _candidate_rank_lookup(chief_result)

    def _sort_key(plan: Dict[str, Any]) -> tuple[int, int]:
        step_id = plan.get("step_id")
        rank = rank_lookup.get(step_id, 10**9)
        return (rank, int(step_id) if isinstance(step_id, int) else 10**9)

    plans.sort(key=lambda item: _sort_key(item if isinstance(item, dict) else {}))


def _fallback_objective(context: Dict[str, Any]) -> str:
    selected = context.get("selected_candidate") if isinstance(context.get("selected_candidate"), dict) else {}
    taxonomy = context.get("swe_candidate_taxonomy") if isinstance(context.get("swe_candidate_taxonomy"), dict) else {}
    negative = ((context.get("derived_constraints") or {}).get("negative_constraints") or [])[:2]
    positive = ((context.get("derived_constraints") or {}).get("positive_requirements") or [])[:2]
    parts: List[str] = []
    primary = str(taxonomy.get("primary_type") or "").strip()
    if primary:
        parts.append(f"Correct the selected SWE step as a `{primary}` failure.")
    reason = str(selected.get("mistake_reason") or "").strip()
    if reason:
        parts.append(reason)
    parts.extend(str(item).strip() for item in negative if str(item).strip())
    parts.extend(str(item).strip() for item in positive if str(item).strip())
    if not parts:
        parts.append("Replace this step with a code-local oracle that changes the failing patch direction.")
    return " ".join(parts[:4]).strip()


def _fallback_replacement_text(context: Dict[str, Any]) -> str:
    selected = context.get("selected_candidate") if isinstance(context.get("selected_candidate"), dict) else {}
    taxonomy = context.get("swe_candidate_taxonomy") if isinstance(context.get("swe_candidate_taxonomy"), dict) else {}
    problem = str(context.get("problem") or "").strip()
    target_entities = context.get("target_entities") if isinstance(context.get("target_entities"), list) else []
    negative = ((context.get("derived_constraints") or {}).get("negative_constraints") or [])[:3]
    positive = ((context.get("derived_constraints") or {}).get("positive_requirements") or [])[:3]
    prior_patches = context.get("failed_patch_memory") if isinstance(context.get("failed_patch_memory"), list) else []

    lines: List[str] = []
    if problem:
        problem_line = " ".join(part.strip() for part in problem.splitlines() if part.strip())[:260].strip()
        lines.append(f"Focus on the actual bug: {problem_line}")
    action_bias = str(taxonomy.get("action_bias") or "").strip()
    if action_bias:
        lines.append(f"SWE repair mode: {action_bias}")
    if prior_patches:
        lines.append(
            "Do not repeat the previously disproven patch direction. "
            f"Latest failed patch evidence: {str((prior_patches[-1] or {}).get('reason') or '').strip()}"
        )
    for item in negative:
        text = str(item).strip()
        if text:
            lines.append(text)
    if target_entities:
        lines.append(
            "Work from the concrete code path instead of a broad workflow guess. "
            f"Prioritize these entities if relevant: {', '.join(str(item) for item in target_entities[:5])}."
        )
    for item in positive:
        text = str(item).strip()
        if text:
            lines.append(text)
    message_excerpt = str(selected.get("selected_message_excerpt") or "").strip()
    if message_excerpt:
        lines.append(
            "Replace the current claim with a code-local oracle: name the file/function or parse-tree condition to inspect, "
            "state the code change shape, and require a targeted fail-before/pass-after repro before submit."
        )
    return "\n\n".join(line for line in lines if line).strip()


def _normalize_generated_plan(
    *,
    step_id: int,
    raw: Dict[str, Any],
    context: Dict[str, Any],
    failure_memory_digest: str,
    model: str,
) -> Dict[str, Any]:
    parsed = raw.get("parsed") if isinstance(raw.get("parsed"), dict) else {}
    objective = str(parsed.get("objective") or "").strip() or _fallback_objective(context)
    replacement_text = str(parsed.get("replacement_text") or "").strip() or _fallback_replacement_text(context)
    expected_effect = str(parsed.get("expected_effect") or "").strip()
    try:
        confidence = float(parsed.get("confidence"))
    except Exception:
        confidence = 0.62
    confidence = max(0.0, min(1.0, confidence))

    return {
        "step_id": int(step_id),
        "agent_in_step": [str((context.get("selected_candidate") or {}).get("message_source") or "SWEAgent").strip()],
        "objective": objective,
        "replace_input_text": replacement_text,
        "dbg_edit_as_input_text": replacement_text,
        "dbg_edit_as_input_json": {
            "content": replacement_text,
            "source": "user",
        },
        "expected_effect": expected_effect,
        "confidence": confidence,
        "planner_source": "swe_local_oracle_v1",
        "failure_memory_digest": failure_memory_digest,
        "planner_model": model,
    }


def _build_prompt(context: Dict[str, Any]) -> str:
    return f"""You are generating a SWE-bench Step6 local oracle.

You are NOT choosing a candidate step. The step is already chosen.
You must rewrite that chosen step into a stronger local oracle that helps the agent produce a materially different and more effective patch.

Core intent:
- do not repeat the same failed patch family,
- do not repeat the same failure mode,
- produce a code-local correction, not generic workflow coaching,
- preserve the current experiment logic: this is still a replacement for one specific step.

Important style rules:
- Output a replacement message that could be injected directly into the trajectory at the selected step.
- The replacement message should be concrete and actionable.
- It should explicitly reject disproven patch hypotheses when the evidence supports that.
- It should identify the likely file/function/symbol/parse-tree condition if inferable from the trace.
- It should specify the next code-edit direction and a targeted fail-before/pass-after verification.
- It should avoid unavailable tools and environment mistakes already seen.
- It should not contain filler, broad restatement of the whole issue, or generic “investigate more” language.

Candidate-taxonomy guidance:
- Treat `swe_candidate_taxonomy.primary_type` as a soft diagnosis of what kind of repair mistake this step represents.
- If it is `wrong_root_cause`, explicitly contrast the disproven diagnosis with the actual failing invariant.
- If it is `wrong_edit_site`, name the exact file/function/call site that must change and warn against helper-only edits.
- If it is `patch_no_effect`, require a code change that produces an observable behavior delta, not just flag plumbing.
- If it is `bad_patch_shape`, demand a smaller, safer diff and reject broad signature churn.
- If it is `verification_path_error`, force the next attempt to use a real test node / valid CLI invocation / explicit dialect.
- If it is `repeated_patch_family`, explicitly reject the old patch family and state how the new patch hypothesis differs.
- If it is `premature_success`, forbid accepting partial signals as success; require checking the still-failing behavior directly.

Context:
{json.dumps(context, ensure_ascii=False, indent=2)}

Return strict JSON only with this schema:
{{
  "objective": "one-sentence purpose of the correction",
  "replacement_text": "the exact replacement message to inject",
  "expected_effect": "how this should change the subsequent patch behavior",
  "confidence": 0.0
}}
"""


def ensure_swe_step6_plan_for_step(
    *,
    chief_result: Dict[str, Any],
    step_id: int,
    mapped_plan: Dict[str, Any],
    trial_compatible: Dict[str, Any],
    failure_memory: Dict[str, Any] | None = None,
    record_result: Dict[str, Any] | None = None,
    output_root: str | os.PathLike[str],
    model: str | None = None,
) -> Dict[str, Any]:
    final_pred = chief_result.setdefault("final_pred", {})
    plans = final_pred.get("injection_plans")
    if not isinstance(plans, list):
        plans = []
        final_pred["injection_plans"] = plans

    planner_source = "swe_local_oracle_v1"
    failure_memory_key = _failure_memory_digest(failure_memory)
    for plan in plans:
        if (
            isinstance(plan, dict)
            and plan.get("step_id") == step_id
            and str(plan.get("planner_source") or "") == planner_source
            and str(plan.get("failure_memory_digest") or "") == failure_memory_key
        ):
            return {"plan": plan, "generated": False, "raw": "", "prompt": "", "context": {}}

    plans[:] = [
        plan
        for plan in plans
        if not (
            isinstance(plan, dict)
            and plan.get("step_id") == step_id
            and str(plan.get("planner_source") or "") == planner_source
        )
    ]

    context = build_swe_step6_context(
        chief_result=chief_result,
        step_id=int(step_id),
        mapped_plan=mapped_plan,
        trial_compatible=trial_compatible,
        failure_memory=failure_memory,
        record_result=record_result,
        output_root=output_root,
    )
    prompt = _build_prompt(context)
    resolved_model = _resolve_model_name(model)
    client = make_openai_client()

    try:
        raw = chat_once_json_detailed(
            client=client,
            model=resolved_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You generate strict JSON step-replacement oracles for SWE-bench replay. "
                        "Return strict JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=2200,
        )
    except Exception as exc:
        raw = {
            "text": "",
            "parsed": {},
            "parse_error": f"{type(exc).__name__}: {exc}",
            "debug": {},
            "response": None,
        }

    plan = _normalize_generated_plan(
        step_id=int(step_id),
        raw=raw,
        context=context,
        failure_memory_digest=failure_memory_key,
        model=resolved_model,
    )
    plans.append(plan)
    _sort_cached_plans(chief_result)
    if not isinstance(final_pred.get("selected_primary_step"), int):
        final_pred["selected_primary_step"] = int(step_id)
    return {
        "plan": plan,
        "generated": True,
        "raw": str(raw.get("text") or ""),
        "prompt": prompt,
        "context": context,
        "response": raw,
    }
