from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from syndebug.chief.chief_swe_taxonomy import derive_swe_candidate_taxonomy


SWE_STEP6_MAX_MESSAGE_CHARS = 1200
SWE_STEP6_MAX_LOCAL_ROWS = 5
SWE_STEP6_MAX_FAILURE_ITEMS = 5
SWE_STEP6_MAX_PREVIOUS_ATTEMPTS = 4


def _compact_text(value: Any, limit: int = SWE_STEP6_MAX_MESSAGE_CHARS) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 15)].rstrip() + "\n...[truncated]"


def _textify_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [str(item).strip() for item in content if str(item).strip()]
        return "\n".join(parts).strip()
    if content is None:
        return ""
    return str(content).strip()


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


def _candidate_by_step(chief_result: Dict[str, Any], step_id: int) -> Dict[str, Any]:
    candidates = ((chief_result.get("step5") or {}).get("candidate_error_steps") or [])
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("step_id") == step_id:
            return candidate
    return {}


def _extract_entities(*texts: str) -> List[str]:
    patterns = [
        r"(src/[A-Za-z0-9_./-]+\.(?:py|sql|yaml|yml|json|cfg|ini|toml))",
        r"(test[s]?/[A-Za-z0-9_./-]+\.(?:py|sql|yaml|yml|json|cfg|ini|toml))",
        r"([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9_]+)",
        r"\b([A-Z]\d{3,4})\b",
        r"\b(TSQL|POSTGRES|MYSQL|BIGQUERY|SNOWFLAKE|ANSI)\b",
    ]
    seen: set[str] = set()
    out: List[str] = []
    for text in texts:
        for pattern in patterns:
            for match in re.findall(pattern, text or ""):
                value = str(match).strip().strip("`")
                if len(value) < 3:
                    continue
                if not re.search(r"[A-Za-z]", value):
                    continue
                if value.lower() in {"python", "pytest", "bash", "shell"}:
                    continue
                if value.lower() in {"i.e", "e.g"}:
                    continue
                if value.startswith("http") or value.lower().endswith(".html"):
                    continue
                key = value.lower()
                if key in seen:
                    continue
                seen.add(key)
                out.append(value)
    return out[:12]


def _load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _round_dirs(output_root: str | Path) -> List[Path]:
    root = Path(output_root).resolve()
    if not root.exists():
        return []
    return sorted(
        [path for path in root.iterdir() if path.is_dir() and re.fullmatch(r"round_\d+_step_\d+", path.name)],
        key=lambda path: path.name,
    )


def _previous_attempt_summaries(output_root: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for round_dir in _round_dirs(output_root):
        replay_result_path = round_dir / "replay_result.json"
        if not replay_result_path.exists():
            continue
        replay_result = _load_json(replay_result_path)
        patch_eval = replay_result.get("patch_eval") if isinstance(replay_result.get("patch_eval"), dict) else {}
        rows.append(
            {
                "label": round_dir.name,
                "chief_step_id": replay_result.get("chief_step_id"),
                "status": replay_result.get("status"),
                "resolved_success": bool(replay_result.get("resolved_success")),
                "evaluation_status": replay_result.get("evaluation_status"),
                "failure_reason": _compact_text(replay_result.get("failure_reason") or replay_result.get("failure") or "", 280),
                "patch_sha": str(
                    patch_eval.get("patch_sha256")
                    or replay_result.get("patch_sha256")
                    or replay_result.get("patch_hash")
                    or ""
                ).strip(),
            }
        )
    return rows[-SWE_STEP6_MAX_PREVIOUS_ATTEMPTS:]


def _local_context_rows(trial_compatible: Dict[str, Any]) -> List[Dict[str, Any]]:
    context_window = trial_compatible.get("context_window")
    if not isinstance(context_window, list):
        return []
    out: List[Dict[str, Any]] = []
    for row in context_window[-SWE_STEP6_MAX_LOCAL_ROWS:]:
        if not isinstance(row, dict):
            continue
        out.append(
            {
                "step_idx": row.get("step_idx"),
                "role": row.get("name"),
                "is_target": bool(row.get("is_failed")),
                "content": _compact_text(_textify_content(row.get("content")), 700),
            }
        )
    return out


def _episode_digests(episodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for episode in episodes[-SWE_STEP6_MAX_FAILURE_ITEMS:]:
        if not isinstance(episode, dict):
            continue
        path_hints = episode.get("path_hints") if isinstance(episode.get("path_hints"), dict) else {}
        out.append(
            {
                "label": episode.get("label"),
                "episode_type": episode.get("episode_type"),
                "failure_modes": _normalize_list(episode.get("failure_modes")),
                "evaluation_status": episode.get("evaluation_status"),
                "failure_reason": _compact_text(episode.get("failure_reason") or "", 220),
                "patch_sha": str(episode.get("patch_sha") or "").strip()[:12],
                "path_hints": {
                    "hosts": _normalize_list(path_hints.get("hosts"))[:3],
                    "queries": _normalize_list(path_hints.get("queries"))[:3],
                },
            }
        )
    return out


def build_swe_step6_context(
    *,
    chief_result: Dict[str, Any],
    step_id: int,
    mapped_plan: Dict[str, Any],
    trial_compatible: Dict[str, Any],
    failure_memory: Dict[str, Any] | None,
    output_root: str | Path,
    record_result: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    candidate = _candidate_by_step(chief_result, step_id)
    message = mapped_plan.get("message") if isinstance(mapped_plan.get("message"), dict) else {}
    selected_message = _textify_content(message.get("content"))
    candidate_info = candidate.get("information") if isinstance(candidate.get("information"), dict) else {}
    failure_memory = failure_memory if isinstance(failure_memory, dict) else {}

    failed_patch_memory = failure_memory.get("failed_patch_memory")
    failed_path_memory = failure_memory.get("failed_path_memory")
    failure_mode_memory = failure_memory.get("failure_mode_memory")
    derived_constraints = failure_memory.get("derived_constraints") if isinstance(failure_memory.get("derived_constraints"), dict) else {}
    episodes = failure_memory.get("episodes") if isinstance(failure_memory.get("episodes"), list) else []

    entities = _extract_entities(
        str(chief_result.get("question") or ""),
        str(trial_compatible.get("mistake_reason") or ""),
        str(candidate_info.get("input") or ""),
        str(candidate_info.get("output") or ""),
        selected_message,
        json.dumps(episodes[-3:], ensure_ascii=False),
    )
    swe_candidate_taxonomy = derive_swe_candidate_taxonomy(
        candidate=candidate,
        mapped_plan=mapped_plan,
        trial_compatible=trial_compatible,
        failure_memory=failure_memory,
        record_result=record_result,
    )

    return {
        "problem": str(chief_result.get("question") or "").strip(),
        "ground_truth": str(chief_result.get("ground_truth") or "").strip(),
        "selected_candidate": {
            "step_id": step_id,
            "candidate_type": _normalize_list(candidate.get("candidate_type")),
            "mistake_reason": str(trial_compatible.get("mistake_reason") or "").strip(),
            "objective_hint": str((candidate.get("impact") or {}).get("explanation") or "").strip(),
            "message_source": str(mapped_plan.get("message_source") or "").strip(),
            "selected_message_excerpt": _compact_text(selected_message, 1400),
            "candidate_input_excerpt": _compact_text(candidate_info.get("input") or "", 500),
            "candidate_output_excerpt": _compact_text(candidate_info.get("output") or "", 500),
        },
        "local_context_rows": _local_context_rows(trial_compatible),
        "failed_patch_memory": (failed_patch_memory or [])[:SWE_STEP6_MAX_FAILURE_ITEMS],
        "failed_path_memory": (failed_path_memory or [])[:SWE_STEP6_MAX_FAILURE_ITEMS],
        "failure_mode_memory": (failure_mode_memory or [])[:SWE_STEP6_MAX_FAILURE_ITEMS],
        "derived_constraints": {
            "negative_constraints": _normalize_list(derived_constraints.get("negative_constraints"))[:SWE_STEP6_MAX_FAILURE_ITEMS],
            "positive_requirements": _normalize_list(derived_constraints.get("positive_requirements"))[:SWE_STEP6_MAX_FAILURE_ITEMS],
        },
        "recent_failure_episodes": _episode_digests(episodes),
        "previous_attempt_summaries": _previous_attempt_summaries(output_root),
        "swe_candidate_taxonomy": swe_candidate_taxonomy,
        "environment_constraints": [
            "Use tools that are reliably available in the SWE testbed. Prefer grep/find/python over rg.",
            "Do not place raw SQL, YAML, or Python prose directly inside bash blocks.",
            "Do not claim success before running a targeted fail-before/pass-after check.",
            "If the issue is SQLFluff-related, include an explicit dialect when reproducing behavior.",
        ],
        "target_entities": entities,
    }
