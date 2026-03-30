from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List


_TAXONOMY_DESCRIPTIONS: Dict[str, str] = {
    "wrong_root_cause": "The agent is reasoning about the wrong invariant or bug cause.",
    "wrong_edit_site": "The patch direction is aimed at the wrong file/function/layer, even if the broad issue is known.",
    "patch_no_effect": "The patch is being generated, but it does not materially change the failing behavior.",
    "bad_patch_shape": "The patch shape is too broad, brittle, or syntactically risky, so it does not survive evaluation.",
    "verification_path_error": "The agent is validating with the wrong test path, command, fixture path, dialect, or unavailable tool.",
    "repeated_patch_family": "The new attempt is drifting back toward a patch family that prior failures already disproved.",
    "premature_success": "The trajectory treats partial signals as success before the real failing behavior is closed.",
}


def _normalize_list(raw: Any) -> List[str]:
    if isinstance(raw, str):
        value = raw.strip()
        return [value] if value else []
    if isinstance(raw, list):
        out: List[str] = []
        for item in raw:
            value = str(item).strip()
            if value:
                out.append(value)
        return out
    return []


def _contains_any(text: str, needles: List[str]) -> bool:
    lowered = str(text or "").lower()
    return any(needle in lowered for needle in needles)


def _add(scores: Dict[str, float], evidence: Dict[str, List[str]], label: str, weight: float, reason: str) -> None:
    scores[label] += float(weight)
    if reason:
        bucket = evidence.setdefault(label, [])
        if reason not in bucket:
            bucket.append(reason)


def derive_swe_candidate_taxonomy(
    *,
    candidate: Dict[str, Any],
    mapped_plan: Dict[str, Any],
    trial_compatible: Dict[str, Any],
    failure_memory: Dict[str, Any] | None,
    record_result: Dict[str, Any] | None,
) -> Dict[str, Any]:
    failure_memory = failure_memory if isinstance(failure_memory, dict) else {}
    record_result = record_result if isinstance(record_result, dict) else {}

    scores: Dict[str, float] = defaultdict(float)
    evidence: Dict[str, List[str]] = {}

    candidate_types = _normalize_list(candidate.get("candidate_type"))
    loop_issue = candidate.get("loop_issue") if isinstance(candidate.get("loop_issue"), dict) else {}
    data_issue = candidate.get("data_issue") if isinstance(candidate.get("data_issue"), dict) else {}
    irrecoverable = candidate.get("irrecoverability_issue") if isinstance(candidate.get("irrecoverability_issue"), dict) else {}
    information = candidate.get("information") if isinstance(candidate.get("information"), dict) else {}

    failure_modes = [
        str(item.get("mode") or "").strip()
        for item in (failure_memory.get("failure_mode_memory") or [])
        if isinstance(item, dict)
    ]
    failed_patch_memory = [item for item in (failure_memory.get("failed_patch_memory") or []) if isinstance(item, dict)]
    failed_path_memory = [item for item in (failure_memory.get("failed_path_memory") or []) if isinstance(item, dict)]
    derived_constraints = failure_memory.get("derived_constraints") if isinstance(failure_memory.get("derived_constraints"), dict) else {}
    negative_constraints = _normalize_list(derived_constraints.get("negative_constraints"))
    positive_requirements = _normalize_list(derived_constraints.get("positive_requirements"))

    candidate_text = "\n".join(
        [
            " ".join(candidate_types),
            str(data_issue.get("data_item") or ""),
            str(data_issue.get("explanation") or ""),
            str(irrecoverable.get("reason") or ""),
            str(information.get("input") or ""),
            str(information.get("output") or ""),
            str(trial_compatible.get("mistake_reason") or ""),
            str(mapped_plan.get("message_source") or ""),
            str(record_result.get("evaluation_status") or ""),
            "\n".join(negative_constraints),
            "\n".join(positive_requirements),
        ]
    )

    if "wrong_information" in candidate_types:
        _add(scores, evidence, "wrong_root_cause", 2.0, "Shared CHIEF already marked this step as wrong_information.")
    if "branch_control" in candidate_types:
        _add(scores, evidence, "wrong_root_cause", 1.0, "Shared CHIEF marked this step as a branch-control error.")
    if "bad_loop_entry" in candidate_types:
        _add(scores, evidence, "wrong_root_cause", 0.8, "This step is a loop-entry branch that likely commits to the wrong debugging direction.")
    if "recovery_suppression" in candidate_types:
        _add(scores, evidence, "premature_success", 1.4, "This step suppresses recovery after a failing signal appears.")

    if bool(data_issue.get("has_issue")) and _contains_any(
        candidate_text,
        [
            "root cause",
            "misdiagnosis",
            "artifact of fixture",
            "implementation itself is fine",
            "only due to fixture",
            "actual bug",
            "invariant",
        ],
    ):
        _add(scores, evidence, "wrong_root_cause", 2.2, "The selected step appears to misdiagnose the real bug cause.")

    if _contains_any(
        candidate_text,
        [
            "actual click",
            "click command",
            "helper or formatter only",
            "actual fix command",
            "real output path",
            "wrong file",
            "wrong function",
            "output emission point",
            "call site",
            "fix command definition",
        ],
    ):
        _add(scores, evidence, "wrong_edit_site", 2.0, "The replay trace suggests the fix is aimed at the wrong file/function/layer.")

    if "patch_no_effect" in failure_modes:
        _add(scores, evidence, "patch_no_effect", 2.4, "Prior episodes generated a patch but did not change the failing behavior.")
    if "test_failure_persists" in failure_modes:
        _add(scores, evidence, "verification_path_error", 1.2, "Failures persist at the test/repro layer; verification needs tightening.")
    if "runtime_failure" in failure_modes:
        _add(scores, evidence, "bad_patch_shape", 1.8, "Prior attempts introduced runtime/syntax/signature failures.")
    if "no_patch" in failure_modes:
        _add(scores, evidence, "premature_success", 0.6, "A previous replay failed to even materialize a concrete patch.")

    if len(failed_patch_memory) >= 2:
        _add(scores, evidence, "repeated_patch_family", 1.6, "Multiple failed patch episodes indicate repeated reuse of the same patch family.")
    if any(str(item.get("patch_sha") or "").strip() for item in failed_patch_memory):
        _add(scores, evidence, "repeated_patch_family", 0.6, "Patch hashes are available, so repeated patch-family drift matters.")

    for item in failed_path_memory:
        host = str(item.get("host") or "").strip().lower()
        query = str(item.get("query") or "").strip()
        if host in {"pytest", "python", "bash", "docker"} or query:
            _add(scores, evidence, "verification_path_error", 1.1, f"Failed validation path already recorded: {host or 'path'} -> {query or 'n/a'}.")
        if "rg" in query.lower() or "dialect" in query.lower() or "path does not exist" in query.lower():
            _add(scores, evidence, "verification_path_error", 0.8, "The failure memory already contains environment/tooling validation mistakes.")

    if _contains_any(
        candidate_text,
        [
            "syntax",
            "signature",
            "duplicate param",
            "duplicate parameters",
            "large edit",
            "broad signature changes",
            "threading `quiet` through multiple functions",
            "brittle",
            "no-op",
        ],
    ):
        _add(scores, evidence, "bad_patch_shape", 2.1, "Previous attempts point to an unsafe or too-broad patch shape.")

    if _contains_any(
        candidate_text,
        [
            "do not regenerate the same patch family",
            "disproves patch family",
            "do not repeat the previously disproven patch direction",
            "do not repeat failed patch idea",
        ],
    ):
        _add(scores, evidence, "repeated_patch_family", 2.0, "Failure memory already explicitly marks a disproven patch family.")

    if irrecoverable.get("is_irrecoverable") or (
        loop_issue.get("is_in_loop") and str(loop_issue.get("loop_role") or "").strip().lower() == "exit"
    ):
        _add(scores, evidence, "premature_success", 1.0, "This step behaves like a terminal acceptance of failure rather than a corrective pivot.")

    if not scores:
        _add(scores, evidence, "wrong_root_cause", 1.0, "Fallback: treat the selected step as a root-cause diagnosis problem.")

    ranking = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    primary_type = ranking[0][0]
    secondary_types = [label for label, score in ranking[1:] if score >= 1.0][:3]

    action_bias = {
        "wrong_root_cause": "Contrast the disproven diagnosis with the actual failing invariant and redirect the patch toward that invariant.",
        "wrong_edit_site": "Name the exact file/function/call site that must change and discourage helper-only edits unless they are on the real execution path.",
        "patch_no_effect": "Demand a behavior-changing patch with an observable before/after delta, not just option plumbing or formatting edits.",
        "bad_patch_shape": "Prefer a smaller, local diff; avoid broad signature threading and syntax-risky edits.",
        "verification_path_error": "Force validation through a real test path/CLI invocation/dialect configuration instead of brittle or nonexistent targets.",
        "repeated_patch_family": "Explicitly reject the old patch family and require the next patch to differ in code hypothesis and edit shape.",
        "premature_success": "Do not treat partial signals or unresolved loops as success; require direct confirmation on the still-failing behavior.",
    }[primary_type]

    return {
        "primary_type": primary_type,
        "secondary_types": secondary_types,
        "scores": {label: round(float(score), 3) for label, score in ranking},
        "descriptions": {label: _TAXONOMY_DESCRIPTIONS[label] for label, _ in ranking[:4]},
        "evidence": {label: evidence.get(label, [])[:3] for label, _ in ranking[:4]},
        "action_bias": action_bias,
        "all_candidate_types": candidate_types,
    }
