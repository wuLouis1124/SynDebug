from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .chief_static import build_client, call_llm_json
from .path_utils import relativize_payload, to_project_relative_str


FIXED_Q_A = 1.0
DYNAMIC_HISTORY_MAX_STEPS = 36
DYNAMIC_HISTORY_MAX_STEP_CHARS = 1500
DYNAMIC_HISTORY_MAX_TOTAL_CHARS = 50000


@dataclass
class CandidateState:
    step_id: int
    message: Optional[int]
    origin_score: float
    current_score: float
    attempted: bool = False
    attempt_rank: Optional[int] = None
    last_delta: float = 0.0
    update_reason: str = ""
    static_order: int = 0


@dataclass
class DynamicRerankState:
    run_dir: str
    lambda_weight: float
    max_rounds: int
    round_index: int = 0
    solved: bool = False
    stop_reason: str = ""
    candidates: List[CandidateState] = field(default_factory=list)
    attempt_history: List[Dict[str, Any]] = field(default_factory=list)


def _clip(value: Any, low: float, high: float, *, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        number = default
    return max(low, min(high, number))


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def dump_json(path: str | Path, payload: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(relativize_payload(payload), ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def _normalize_candidate_types(raw: Any) -> List[str]:
    if isinstance(raw, str):
        value = raw.strip()
        return [value] if value else []
    if isinstance(raw, Iterable) and not isinstance(raw, (dict, bytes, bytearray, str)):
        values: List[str] = []
        for item in raw:
            value = str(item).strip()
            if value:
                values.append(value)
        return values
    return []


def _candidate_lookup(chief_result: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    candidates = ((chief_result.get("step5") or {}).get("candidate_error_steps") or [])
    if not isinstance(candidates, list):
        return out
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        step_id = candidate.get("step_id")
        if isinstance(step_id, int):
            out[step_id] = candidate
    return out


def build_initial_state(
    *,
    run_dir: str | Path,
    chief_result: Dict[str, Any],
    lambda_weight: float = 0.5,
    max_rounds: int = 5,
) -> DynamicRerankState:
    candidates: List[CandidateState] = []
    for order, candidate in enumerate(((chief_result.get("step5") or {}).get("candidate_error_steps") or [])):
        if not isinstance(candidate, dict):
            continue
        step_id = candidate.get("step_id")
        if not isinstance(step_id, int):
            continue
        message = candidate.get("message")
        if not isinstance(message, int):
            message = None
        origin_score = _clip(candidate.get("confidence"), 0.0, 1.0, default=0.0)
        candidates.append(
            CandidateState(
                step_id=step_id,
                message=message,
                origin_score=origin_score,
                current_score=origin_score,
                static_order=order,
            )
        )

    if not candidates:
        raise RuntimeError("No replayable candidates found in static backend candidate_error_steps.")

    return DynamicRerankState(
        run_dir=str(to_project_relative_str(Path(run_dir).resolve())),
        lambda_weight=float(lambda_weight),
        max_rounds=int(max_rounds),
        candidates=candidates,
    )


def select_next_candidate(state: DynamicRerankState) -> CandidateState | None:
    remaining = [candidate for candidate in state.candidates if not candidate.attempted]
    if not remaining:
        return None
    remaining.sort(key=lambda item: (-item.current_score, item.static_order, item.step_id))
    return remaining[0]


def resolve_dynamic_model(model: str | None = None) -> str:
    return (
        model
        or os.getenv("CHIEF_DYNAMIC_RERANK_MODEL")
        or os.getenv("CHIEF_STEP6_MODEL")
        or os.getenv("CHIEF_MODEL")
        or os.getenv("OPENAI_MODEL")
        or "gpt-5.1-low"
    )


def _truncate_text(text: str, limit: int) -> str:
    text = str(text or "").strip()
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: max(0, limit - 15)].rstrip() + "\n...[truncated]"


def _compact_history_rows(
    history: List[Dict[str, Any]],
    *,
    focus_steps: List[int] | None = None,
    max_steps: int = DYNAMIC_HISTORY_MAX_STEPS,
) -> List[Dict[str, Any]]:
    if len(history) <= max_steps:
        return history

    indexed = list(enumerate(history))
    selected: List[tuple[int, Dict[str, Any]]] = []
    selected_indices: set[int] = set()
    focus = {int(step) for step in (focus_steps or []) if isinstance(step, int)}

    def _add(index: int) -> None:
        if index < 0 or index >= len(history) or index in selected_indices:
            return
        selected_indices.add(index)
        selected.append((index, history[index]))

    if focus:
        for index, row in indexed:
            step_idx = row.get("step_idx")
            if isinstance(step_idx, int) and step_idx in focus:
                for offset in (-1, 0, 1):
                    _add(index + offset)

    head_keep = min(3, len(history))
    tail_keep = min(8, len(history))
    for index in range(head_keep):
        _add(index)
    for index in range(len(history) - tail_keep, len(history)):
        _add(index)

    for index, _ in reversed(indexed):
        if len(selected_indices) >= max_steps:
            break
        _add(index)

    selected.sort(key=lambda item: item[0])
    return [row for _, row in selected[:max_steps]]


def _semantic_history_to_text(
    payload: Dict[str, Any],
    *,
    focus_steps: List[int] | None = None,
    max_steps: int = DYNAMIC_HISTORY_MAX_STEPS,
    max_step_chars: int = DYNAMIC_HISTORY_MAX_STEP_CHARS,
    max_total_chars: int = DYNAMIC_HISTORY_MAX_TOTAL_CHARS,
) -> str:
    history = payload.get("history")
    if not isinstance(history, list):
        return ""
    original_steps = len(history)
    history = _compact_history_rows(
        [row for row in history if isinstance(row, dict)],
        focus_steps=focus_steps,
        max_steps=max_steps,
    )
    lines: List[str] = []
    total_chars = 0
    for row in history:
        step_idx = row.get("step_idx")
        role = str(row.get("role") or "Unknown").strip()
        content = _truncate_text(str(row.get("content") or ""), max_step_chars)
        block = f"[step {step_idx} | role {role}]\n{content}"
        if total_chars + len(block) > max_total_chars:
            lines.append("[history truncated due to total length]")
            break
        lines.append(block)
        total_chars += len(block)
    if original_steps > len(history):
        lines.insert(0, f"[history summary] showing {len(history)} of {original_steps} steps after compaction")
    return "\n\n".join(lines)


def _format_graph_text(chief_result: Dict[str, Any]) -> str:
    graph = chief_result.get("dag_graph")
    if graph is None:
        return "{}"
    return json.dumps(graph, ensure_ascii=False, indent=2)


def _candidate_block(candidate: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "step_id": candidate.get("step_id"),
        "message": candidate.get("message"),
        "candidate_type": _normalize_candidate_types(candidate.get("candidate_type")),
        "confidence": candidate.get("confidence"),
        "loop_issue": candidate.get("loop_issue"),
        "data_issue": candidate.get("data_issue"),
        "irrecoverability_issue": candidate.get("irrecoverability_issue"),
        "impact": candidate.get("impact"),
        "information": candidate.get("information"),
    }


def _remaining_candidates_block(
    remaining: List[CandidateState],
    candidate_lookup: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    block: List[Dict[str, Any]] = []
    for candidate in remaining:
        raw = candidate_lookup.get(candidate.step_id, {})
        item = _candidate_block(raw)
        item["origin_score"] = candidate.origin_score
        item["current_score"] = candidate.current_score
        item["message"] = candidate.message
        block.append(item)
    return block


def build_dynamic_update_prompt(
    *,
    chief_result: Dict[str, Any],
    old_history_payload: Dict[str, Any],
    new_history_payload: Dict[str, Any],
    replay_result: Dict[str, Any],
    replay_eval: Dict[str, Any] | None,
    selected_candidate: CandidateState,
    selected_plan: Dict[str, Any],
    remaining_candidates: List[CandidateState],
) -> str:
    candidate_lookup = _candidate_lookup(chief_result)
    target_candidate = candidate_lookup.get(selected_candidate.step_id, {})
    question = str(chief_result.get("question") or old_history_payload.get("problem_statement") or "").strip()
    focus_steps = [selected_candidate.step_id] + [candidate.step_id for candidate in remaining_candidates]
    old_history_text = _semantic_history_to_text(old_history_payload, focus_steps=focus_steps)
    new_history_text = _semantic_history_to_text(new_history_payload, focus_steps=focus_steps)
    if not new_history_text:
        new_history_text = "[NO USABLE REPLAY HISTORY AVAILABLE]"

    replay_summary = {
        "status": replay_result.get("status"),
        "replay_success": replay_result.get("replay_success"),
        "success_gate_metric": replay_result.get("success_gate_metric"),
        "selected_primary_step": replay_result.get("selected_primary_step"),
        "selected_primary_message": replay_result.get("selected_primary_message"),
        "num_samples_completed": replay_result.get("num_samples_completed"),
        "errors": replay_result.get("errors"),
        "usage": replay_result.get("usage"),
        "replay_time_seconds": replay_result.get("replay_time_seconds"),
        "replay_eval": replay_eval or {},
    }
    target_block = {
        "selected_step_id": selected_candidate.step_id,
        "selected_message": selected_candidate.message,
        "origin_score": selected_candidate.origin_score,
        "current_score": selected_candidate.current_score,
        "candidate_node": _candidate_block(target_candidate),
        "selected_plan": selected_plan,
        "replay_result_summary": replay_summary,
    }
    remaining_block = _remaining_candidates_block(remaining_candidates, candidate_lookup)
    graph_text = _format_graph_text(chief_result)

    return f"""You are performing dynamic candidate reranking after one replay round in a LocAgent code localization debugging workflow.

Original task:
{question}

Old trajectory tau_old:
{old_history_text}

New trajectory tau_new (obtained after replaying candidate A with an oracle intervention):
{new_history_text}

Static causal graph:
{graph_text}

Current replay target A:
{json.dumps(target_block, ensure_ascii=False, indent=2)}

Remaining candidates to update:
{json.dumps(remaining_block, ensure_ascii=False, indent=2)}

Definitions:
1. Every candidate is anchored by a step_id from tau_old only.
2. A step_id does not need to exist in tau_new.
3. For any remaining candidate C, evaluate the anomaly pattern represented by step_id=C in tau_old, and judge how much that anomaly pattern still exists in tau_new.
4. Improvements should be judged by whether the replay makes localization more likely to recover the correct files/modules/entities, not merely whether the conversation changed.

Global quantities:
- replay_valid = q_A, fixed value {FIXED_Q_A}
- task_improvement = G_A, value in [-1,1]

Candidate-level quantities for each remaining candidate C:
- phi = Φ_A(C), value in [-1,1]
  Definition:
  phi = S_loc(C; tau_new) - S_loc(C; tau_old)
  Meaning:
  phi < 0 means the anomaly pattern represented by C is weaker in tau_new and has improved.
  phi > 0 means the anomaly pattern represented by C is stronger in tau_new and has worsened.

- rho = ρ_AC, value in [0,1]
  Use the static causal graph to judge causal relatedness between A and C.
  Prefer graph-based causal dependence, not positional proximity.
  Recommended values:
  1.0 = strong causal relation
  0.5 = weak causal relation
  0.0 = nearly no causal relation

- kappa = κ(A,C), value in [0,1]
  Same-cluster strength between A and C.

- eta = η(A,C), value in [0,1]
  Bridge strength between A and C.

- k_term = K_AC, value in [-1,1]
  K_AC is an expectation term, not a direct observation.
  Formula:
  K_AC = kappa(A, C) * G_A * Avg_{{X in K(A) \\ {{C}}}} [ Phi_A(X) ]
  Here K(A) is the set of candidates in the same failure cluster as A.
  If K(A) \\ {{C}} is empty, set k_term = 0.

- h_term = H_AC, value in [-1,1]
  H_AC is an expectation term, not a direct observation.
  Formula:
  H_AC = eta(A, C) * Avg_{{X in H(A, C)}} [ Phi_A(X) ]
  Here H(A, C) is the set of candidates most relevant to the bridge structure around C.
  If H(A, C) is empty, set h_term = 0.

- delta = Δ_A(C), value in [-1,1]
  Formula:
  delta = q_A * rho * (phi + k_term + h_term)

Requirements:
- Evaluate only the listed remaining candidates.
- Keep all numeric values within their required ranges.
- K_AC and H_AC must be treated as expectation terms.
- delta must be numerically and semantically consistent with phi, rho, kappa, eta, k_term, and h_term.
- Use concise reasons.

Return strict JSON only:
{{
  "replay_valid": {FIXED_Q_A},
  "task_improvement": 0.0,
  "candidate_updates": [
    {{
      "step_id": 0,
      "phi": 0.0,
      "rho": 0.0,
      "kappa": 0.0,
      "eta": 0.0,
      "k_term": 0.0,
      "h_term": 0.0,
      "delta": 0.0,
      "reason": "brief explanation"
    }}
  ]
}}"""


def _normalize_update_item(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "step_id": item.get("step_id"),
        "phi": _clip(item.get("phi"), -1.0, 1.0),
        "rho": _clip(item.get("rho"), 0.0, 1.0),
        "kappa": _clip(item.get("kappa"), 0.0, 1.0),
        "eta": _clip(item.get("eta"), 0.0, 1.0),
        "k_term": _clip(item.get("k_term"), -1.0, 1.0),
        "h_term": _clip(item.get("h_term"), -1.0, 1.0),
        "delta": _clip(item.get("delta"), -1.0, 1.0),
        "reason": str(item.get("reason") or "").strip(),
    }


def call_dynamic_rerank_model(
    *,
    prompt: str,
    model: str | None = None,
) -> Dict[str, Any]:
    resolved_model = resolve_dynamic_model(model)
    client = build_client()
    response = call_llm_json(
        llm_client=client,
        model=resolved_model,
        prompt=prompt,
        temperature=0.0,
    )
    return {
        "model": resolved_model,
        "prompt": prompt,
        "raw_text": response.get("text"),
        "parsed": response.get("parsed"),
        "usage": response.get("usage"),
    }


def normalize_dynamic_response(
    raw_result: Dict[str, Any],
    *,
    remaining_step_ids: List[int],
) -> Dict[str, Any]:
    parsed = raw_result.get("parsed")
    if not isinstance(parsed, dict):
        return {
            "replay_valid": FIXED_Q_A,
            "task_improvement": 0.0,
            "candidate_updates": [
                {
                    "step_id": step_id,
                    "phi": 0.0,
                    "rho": 0.0,
                    "kappa": 0.0,
                    "eta": 0.0,
                    "k_term": 0.0,
                    "h_term": 0.0,
                    "delta": 0.0,
                    "reason": "LLM did not return parseable JSON.",
                }
                for step_id in remaining_step_ids
            ],
            "_parse_error": True,
            "_llm_replay_valid": None,
        }

    llm_replay_valid = 1 if int(_clip(parsed.get("replay_valid"), 0, 1)) >= 1 else 0
    replay_valid = FIXED_Q_A
    task_improvement = _clip(parsed.get("task_improvement"), -1.0, 1.0)
    updates_raw = parsed.get("candidate_updates")
    by_step: Dict[int, Dict[str, Any]] = {}
    if isinstance(updates_raw, list):
        for item in updates_raw:
            if not isinstance(item, dict):
                continue
            step_id = item.get("step_id")
            if isinstance(step_id, int) and step_id in remaining_step_ids:
                by_step[step_id] = _normalize_update_item(item)

    updates: List[Dict[str, Any]] = []
    for step_id in remaining_step_ids:
        normalized = by_step.get(step_id)
        if normalized is None:
            normalized = {
                "step_id": step_id,
                "phi": 0.0,
                "rho": 0.0,
                "kappa": 0.0,
                "eta": 0.0,
                "k_term": 0.0,
                "h_term": 0.0,
                "delta": 0.0,
                "reason": "No update returned for this candidate.",
            }
        updates.append(normalized)

    return {
        "replay_valid": replay_valid,
        "task_improvement": task_improvement,
        "candidate_updates": updates,
        "_parse_error": False,
        "_llm_replay_valid": llm_replay_valid,
    }


def apply_dynamic_updates(
    *,
    state: DynamicRerankState,
    selected_step_id: int,
    normalized_result: Dict[str, Any],
) -> None:
    update_map = {
        int(item["step_id"]): item
        for item in normalized_result.get("candidate_updates") or []
        if isinstance(item, dict) and isinstance(item.get("step_id"), int)
    }
    for candidate in state.candidates:
        if candidate.step_id == selected_step_id:
            candidate.attempted = True
            candidate.attempt_rank = state.round_index
            continue
        if candidate.attempted:
            continue
        item = update_map.get(candidate.step_id)
        if item is None:
            continue
        delta = _clip(item.get("delta"), -1.0, 1.0)
        candidate.current_score = _clip(candidate.current_score + state.lambda_weight * delta, 0.0, 1.0)
        candidate.last_delta = delta
        candidate.update_reason = str(item.get("reason") or "").strip()


def dynamic_state_to_jsonable(state: DynamicRerankState) -> Dict[str, Any]:
    return {
        "run_dir": state.run_dir,
        "lambda_weight": state.lambda_weight,
        "max_rounds": state.max_rounds,
        "round_index": state.round_index,
        "solved": state.solved,
        "stop_reason": state.stop_reason,
        "candidates": [asdict(candidate) for candidate in state.candidates],
        "attempt_history": state.attempt_history,
    }


def save_dynamic_state(path: str | Path, state: DynamicRerankState) -> None:
    dump_json(path, dynamic_state_to_jsonable(state))
