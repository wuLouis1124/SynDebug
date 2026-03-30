from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def _load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_swe_alignment(path: str | Path) -> Dict[int, Dict[str, Any]]:
    payload = _load_json(path)
    alignments = payload.get("alignments")
    mapping: Dict[int, Dict[str, Any]] = {}
    if not isinstance(alignments, list):
        return mapping
    for row in alignments:
        if not isinstance(row, dict):
            continue
        anchor = row.get("anchor_llm_step")
        if isinstance(anchor, int):
            mapping[anchor] = row
    return mapping


def load_swe_semantic_history(path: str | Path) -> List[Dict[str, Any]]:
    payload = _load_json(path)
    history = payload.get("history")
    return history if isinstance(history, list) else []


def map_plan_to_swe(*, plan: Dict[str, Any], alignment_path: str | Path, semantic_history_path: str | Path) -> Dict[str, Any]:
    chief_step_id = plan.get("step_id")
    if not isinstance(chief_step_id, int):
        raise ValueError(f"Invalid CHIEF step id: {chief_step_id}")

    alignment_lookup = load_swe_alignment(alignment_path)
    alignment_row = alignment_lookup.get(chief_step_id)
    if alignment_row is None:
        raise KeyError(f"No SWE alignment entry for CHIEF step {chief_step_id}")

    history = load_swe_semantic_history(semantic_history_path)
    history_row = next(
        (
            row
            for row in history
            if isinstance(row, dict) and row.get("step_idx") == chief_step_id
        ),
        None,
    )

    semantic_index = alignment_row.get("semantic_index")
    trajectory_step_id = alignment_row.get("trajectory_step_id")
    llm_span = alignment_row.get("llm_span") if isinstance(alignment_row.get("llm_span"), list) else [chief_step_id]

    return {
        "chief_step_id": chief_step_id,
        "llm_step_idx": chief_step_id,
        "runtime_step_idx": chief_step_id,
        "inject_step": chief_step_id,
        "runtime_timestamp": None,
        "runtime_ts_prev": None,
        "message_type": "SWEAgentSemanticStep",
        "message_source": (history_row or {}).get("role") or "SWEAgent",
        "message_locator": {
            "semantic_index": semantic_index,
            "trajectory_step_id": trajectory_step_id,
            "llm_span": llm_span,
            "anchor_llm_step": chief_step_id,
        },
        "message": {
            "step_idx": chief_step_id,
            "role": (history_row or {}).get("role") or "SWEAgent",
            "content": (history_row or {}).get("content"),
        },
        "mapping_row": alignment_row,
    }