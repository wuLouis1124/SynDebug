from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

from syndebug.chief.llm_utils import chat_once_json_detailed, make_openai_client


SWE_FAILURE_MEMORY_MAX_HISTORY_STEPS = 16
SWE_FAILURE_MEMORY_MAX_STEP_CHARS = 900
SWE_FAILURE_MEMORY_MAX_TOTAL_CHARS = 9000

_KNOWN_PATH_MARKERS = {
    "github": "github",
    "pytest": "pytest",
    "pip": "pip",
    "python": "python",
    "docker": "docker",
}


def _patch_sha_from_payload(payload: Dict[str, Any] | None) -> str:
    if not isinstance(payload, dict):
        return ""
    patch_eval = payload.get("patch_eval") if isinstance(payload.get("patch_eval"), dict) else {}
    for value in [
        patch_eval.get("patch_sha256"),
        payload.get("patch_sha256"),
        payload.get("patch_hash"),
    ]:
        text = str(value or "").strip()
        if text:
            return text
    return ""


def _compact_text(text: str, limit: int) -> str:
    value = str(text or "").strip()
    if limit <= 0 or len(value) <= limit:
        return value
    return value[: max(0, limit - 15)].rstrip() + "\n...[truncated]"


def _load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _history_excerpt(payload: Dict[str, Any]) -> str:
    rows = payload.get("history")
    if not isinstance(rows, list):
        return ""
    compact_rows = [row for row in rows if isinstance(row, dict)]
    compact_rows = compact_rows[-SWE_FAILURE_MEMORY_MAX_HISTORY_STEPS:]
    blocks: List[str] = []
    total = 0
    for row in compact_rows:
        step_idx = row.get("step_idx")
        role = str(row.get("role") or "unknown").strip()
        content = _compact_text(str(row.get("content") or ""), SWE_FAILURE_MEMORY_MAX_STEP_CHARS)
        block = f"[step {step_idx} | role {role}]\n{content}"
        if total + len(block) > SWE_FAILURE_MEMORY_MAX_TOTAL_CHARS:
            blocks.append("[history truncated due to total length]")
            break
        blocks.append(block)
        total += len(block)
    return "\n\n".join(blocks)


def _extract_urls(text: str) -> List[str]:
    seen: set[str] = set()
    items: List[str] = []
    for match in re.findall(r"https?://[^\s)>\"]+", text or "", flags=re.IGNORECASE):
        host = re.sub(r"^https?://", "", match, flags=re.IGNORECASE).split("/", 1)[0].lower()
        if host and host not in seen:
            seen.add(host)
            items.append(host)
    lowered = str(text or "").lower()
    for marker, value in _KNOWN_PATH_MARKERS.items():
        if marker in lowered and value not in seen:
            seen.add(value)
            items.append(value)
    return items


def _extract_query_hints(text: str) -> List[str]:
    candidates: List[str] = []
    patterns = [
        r'query["\']?\s*[:=]\s*["\']([^"\']{3,180})["\']',
        r'path["\']?\s*[:=]\s*["\']([^"\']{3,180})["\']',
        r"test(?:s)?\s+([A-Za-z0-9_./:-]{3,180})",
    ]
    seen: set[str] = set()
    for pattern in patterns:
        for match in re.findall(pattern, text or "", flags=re.IGNORECASE):
            value = re.sub(r"\s+", " ", str(match or "")).strip(" .,:;\"'`")
            if len(value) < 3:
                continue
            normalized = value.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            candidates.append(value)
    return candidates[:6]


def _detect_failure_modes(
    *,
    replay_status: str,
    evaluation_status: str,
    failure_reason: str,
    exception: str,
    semantic_error: str,
    history_excerpt: str,
    patch_generated: bool,
    resolved_success: bool,
) -> List[str]:
    modes: List[str] = []
    lowered = " \n".join(
        [
            str(replay_status or "").lower(),
            str(evaluation_status or "").lower(),
            str(failure_reason or "").lower(),
            str(exception or "").lower(),
            str(semantic_error or "").lower(),
            str(history_excerpt or "").lower(),
        ]
    )
    if not patch_generated:
        modes.append("no_patch")
    if patch_generated and not resolved_success:
        modes.append("patch_no_effect")
    if "timeout" in lowered or "timed out" in lowered:
        modes.append("timeout")
    if "connection" in lowered or "bad gateway" in lowered or "service unavailable" in lowered:
        modes.append("connection_failure")
    if "json" in lowered and "parse" in lowered:
        modes.append("json_parse_failure")
    if "launch_error" in lowered or "runtime_error" in lowered or "traceback" in lowered:
        modes.append("runtime_failure")
    if "pytest" in lowered or "test" in lowered:
        modes.append("test_failure_persists")
    return list(dict.fromkeys(modes))


def _episode_payload(
    *,
    label: str,
    episode_type: str,
    semantic_payload: Dict[str, Any],
    replay_status: str,
    patch_generated: bool,
    patch_evaluated: bool,
    resolved_success: bool,
    evaluation_status: str,
    failure_reason: str,
    exception: str,
    semantic_error: str,
    patch_sha: str = "",
) -> Dict[str, Any]:
    excerpt = _history_excerpt(semantic_payload or {})
    path_text = "\n".join(
        [
            excerpt,
            str(failure_reason or ""),
            str(exception or ""),
            str(evaluation_status or ""),
        ]
    )
    return {
        "label": label,
        "episode_type": episode_type,
        "replay_status": replay_status,
        "patch_generated": patch_generated,
        "patch_evaluated": patch_evaluated,
        "resolved_success": resolved_success,
        "evaluation_status": evaluation_status,
        "failure_reason": failure_reason,
        "exception": exception,
        "semantic_error": semantic_error,
        "path_hints": {
            "hosts": _extract_urls(path_text),
            "queries": _extract_query_hints(path_text),
        },
        "failure_modes": _detect_failure_modes(
            replay_status=replay_status,
            evaluation_status=evaluation_status,
            failure_reason=failure_reason,
            exception=exception,
            semantic_error=semantic_error,
            history_excerpt=excerpt,
            patch_generated=patch_generated,
            resolved_success=resolved_success,
        ),
        "patch_sha": str(patch_sha or "").strip(),
        "history_excerpt": excerpt,
    }


def _round_dirs(output_root: str | Path) -> List[Path]:
    root = Path(output_root).resolve()
    if not root.exists():
        return []
    return sorted(
        [
            path
            for path in root.iterdir()
            if path.is_dir() and re.fullmatch(r"round_\d+_step_\d+", path.name)
        ],
        key=lambda path: path.name,
    )


def collect_swe_failure_episodes(
    *,
    baseline_semantic_payload: Dict[str, Any],
    record_result: Dict[str, Any] | None,
    output_root: str | Path,
) -> List[Dict[str, Any]]:
    base = record_result or {}
    episodes = [
        _episode_payload(
            label="record",
            episode_type="record_failure",
            semantic_payload=baseline_semantic_payload,
            replay_status="record_failure",
            patch_generated=bool(base.get("patch_generated")),
            patch_evaluated=bool(base.get("patch_evaluated")),
            resolved_success=bool(base.get("resolved_success")),
            evaluation_status=str(base.get("evaluation_status") or ""),
            failure_reason=str((base.get("patch_eval") or {}).get("prepare_error") or ""),
            exception="",
            semantic_error="",
            patch_sha=_patch_sha_from_payload(base),
        )
    ]

    for round_dir in _round_dirs(output_root):
        replay_result_path = round_dir / "replay_result.json"
        if not replay_result_path.exists():
            continue
        replay_result = _load_json(replay_result_path)
        if bool(replay_result.get("resolved_success")):
            continue
        semantic_path = Path(replay_result.get("semantic_history_path") or round_dir / "replay_semantic_history.json")
        semantic_payload = _load_json(semantic_path) if semantic_path.exists() else {"question": "", "ground_truth": "", "history": []}
        episodes.append(
            _episode_payload(
                label=round_dir.name,
                episode_type="failed_replay",
                semantic_payload=semantic_payload,
                replay_status=str(replay_result.get("status") or ""),
                patch_generated=bool(replay_result.get("patch_generated")),
                patch_evaluated=bool(replay_result.get("patch_evaluated")),
                resolved_success=bool(replay_result.get("resolved_success")),
                evaluation_status=str(replay_result.get("evaluation_status") or ""),
                failure_reason=str(replay_result.get("failure_reason") or replay_result.get("failure") or ""),
                exception=str(replay_result.get("exception") or ""),
                semantic_error=str(replay_result.get("semantic_error") or ""),
                patch_sha=_patch_sha_from_payload(replay_result),
            )
        )
    return episodes


def _resolve_failure_memory_model(model: str | None = None) -> str:
    resolved = (
        model
        or os.getenv("CHIEF_FAILURE_MEMORY_MODEL")
        or os.getenv("CHIEF_STEP6_MODEL")
        or os.getenv("CHIEF_MODEL")
        or os.getenv("OPENAI_MODEL")
    )
    if not resolved or not str(resolved).strip():
        raise RuntimeError("Missing model for SWE failure memory summarization")
    return str(resolved).strip()


def _normalize_failure_memory(raw: Dict[str, Any], *, episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    parsed = raw.get("parsed") if isinstance(raw.get("parsed"), dict) else {}
    failed_patch_memory = parsed.get("failed_patch_memory")
    failed_path_memory = parsed.get("failed_path_memory")
    failure_mode_memory = parsed.get("failure_mode_memory")
    derived_constraints = parsed.get("derived_constraints")

    if not isinstance(failed_patch_memory, list):
        failed_patch_memory = []
    if not isinstance(failed_path_memory, list):
        failed_path_memory = []
    if not isinstance(failure_mode_memory, list):
        failure_mode_memory = []
    if not isinstance(derived_constraints, dict):
        derived_constraints = {}

    negative_constraints = derived_constraints.get("negative_constraints")
    positive_requirements = derived_constraints.get("positive_requirements")
    if not isinstance(negative_constraints, list):
        negative_constraints = []
    if not isinstance(positive_requirements, list):
        positive_requirements = []

    return {
        "model": raw.get("model"),
        "episodes_analyzed": len(episodes),
        "failed_patch_memory": failed_patch_memory,
        "failed_path_memory": failed_path_memory,
        "failure_mode_memory": failure_mode_memory,
        "derived_constraints": {
            "negative_constraints": [str(item).strip() for item in negative_constraints if str(item).strip()],
            "positive_requirements": [str(item).strip() for item in positive_requirements if str(item).strip()],
        },
        "raw_text": raw.get("text") or "",
        "parse_error": raw.get("parse_error") or "",
    }


def _heuristic_failure_memory(*, episodes: List[Dict[str, Any]], model: str, error: str = "") -> Dict[str, Any]:
    failed_patch_memory: List[Dict[str, Any]] = []
    failed_path_memory: List[Dict[str, Any]] = []
    failure_mode_memory: List[Dict[str, Any]] = []
    negative_constraints: List[str] = []
    positive_requirements: List[str] = []

    seen_patch: set[tuple[str, str]] = set()
    seen_path: set[tuple[str, str, str]] = set()
    seen_modes: set[tuple[str, str]] = set()

    def _path_negative_constraint(host: str, query: str) -> str:
        host_l = host.lower().strip()
        query_l = query.lower().strip()
        if host_l == "pytest" and query:
            return f"Do not rerun nonexistent or unverified pytest target `{query}`; discover a real test node first."
        if "rg" in query_l:
            return "Do not use `rg`/ripgrep in this environment; use `grep -R`, `find`, or `python -c`."
        if "dialect" in query_l or "--quiet" in query_l:
            return "Do not validate SQLFluff CLI behavior without an explicit dialect and a real command invocation."
        if "path does not exist" in query_l or "fixture" in query_l:
            return f"Do not hardcode fixture or file paths like `{query}` before verifying they exist in the repo."
        if host_l == "bash":
            return "Do not paste Python/SQL/YAML fragments directly into bash blocks; keep shell and code separate."
        if host_l:
            return f"Do not route the next attempt through the failed `{host}` path again without changing the repair strategy."
        if query:
            return f"Do not repeat failed validation target `{query}` without a materially different patch hypothesis."
        return ""

    def _path_positive_requirement(host: str, query: str) -> str:
        host_l = host.lower().strip()
        query_l = query.lower().strip()
        if host_l == "pytest":
            return "Use a real existing pytest node or first discover the relevant test file before validating the patch."
        if "rg" in query_l:
            return "Use repository-available search tools (`grep -R`, `find`, `python`) to inspect the actual code path."
        if "dialect" in query_l or "--quiet" in query_l:
            return "Validate quiet-mode behavior with an explicit dialect and a controlled CLI invocation."
        if "fixture" in query_l:
            return "Treat fixture paths as read-only unless the test explicitly expects them to change."
        if host_l == "bash":
            return "Keep verification commands shell-safe and move structured snippets into file edits or Python one-liners."
        return ""

    for episode in episodes:
        label = str(episode.get("label") or "")
        evaluation_status = str(episode.get("evaluation_status") or "").strip()
        failure_reason = str(episode.get("failure_reason") or "").strip()
        patch_key = (evaluation_status, failure_reason)
        if (evaluation_status or failure_reason) and patch_key not in seen_patch:
            seen_patch.add(patch_key)
            failed_patch_memory.append(
                {
                    "episode": label,
                    "evaluation_status": evaluation_status,
                    "failure_reason": failure_reason,
                    "patch_sha": str(episode.get("patch_sha") or ""),
                    "reason": "Previously observed unresolved patch outcome.",
                }
            )
            if failure_reason:
                negative_constraints.append(f"Do not regenerate the failed patch idea `{failure_reason}`.")
            if str(episode.get("patch_sha") or "").strip():
                negative_constraints.append(
                    "Do not regenerate the same patch family as the previous failed patch "
                    f"(patch_sha={str(episode.get('patch_sha') or '').strip()[:12]}...)."
                )

        path_hints = episode.get("path_hints") if isinstance(episode.get("path_hints"), dict) else {}
        hosts = [str(item).strip() for item in (path_hints.get("hosts") or []) if str(item).strip()]
        queries = [str(item).strip() for item in (path_hints.get("queries") or []) if str(item).strip()]
        host = hosts[0] if hosts else ""
        query = queries[0] if queries else ""
        path_key = (label, host, query)
        if (host or query) and path_key not in seen_path:
            seen_path.add(path_key)
            failed_path_memory.append(
                {
                    "episode": label,
                    "host": host,
                    "query": query,
                    "reason": "Previously observed failed reasoning or tool path.",
                }
            )
            neg = _path_negative_constraint(host, query)
            pos = _path_positive_requirement(host, query)
            if neg:
                negative_constraints.append(neg)
            if pos:
                positive_requirements.append(pos)

        for mode in episode.get("failure_modes") or []:
            mode_text = str(mode).strip()
            if not mode_text:
                continue
            mode_key = (label, mode_text)
            if mode_key in seen_modes:
                continue
            seen_modes.add(mode_key)
            failure_mode_memory.append(
                {
                    "episode": label,
                    "mode": mode_text,
                    "reason": "Previously observed repair failure mode.",
                }
            )
            if mode_text == "patch_no_effect":
                positive_requirements.append("The next intervention must change a more decisive reasoning or code-edit step, not a superficial reformulation.")
                positive_requirements.append("Explain how the next patch direction differs in root-cause assumption from the previously failed patch.")
            elif mode_text == "no_patch":
                positive_requirements.append("The next intervention must force a concrete patch-producing action.")
            elif mode_text == "runtime_failure":
                positive_requirements.append("Prefer a simpler, more robust action path that avoids brittle execution patterns.")
            elif mode_text == "test_failure_persists":
                positive_requirements.append("Target the failing test path or failing code path directly instead of broad exploratory edits.")
                positive_requirements.append("Require a fail-before/pass-after targeted reproduction before claiming success.")
            elif mode_text == "timeout":
                positive_requirements.append("Prefer a shorter, more direct repair path instead of repeated long exploration.")

    if not positive_requirements:
        positive_requirements.append("The next intervention must force one concrete corrective action instead of abstract replanning.")

    return {
        "model": model,
        "episodes_analyzed": len(episodes),
        "failed_patch_memory": failed_patch_memory,
        "failed_path_memory": failed_path_memory,
        "failure_mode_memory": failure_mode_memory,
        "derived_constraints": {
            "negative_constraints": negative_constraints,
            "positive_requirements": positive_requirements,
        },
        "raw_text": "",
        "parse_error": error,
        "fallback_used": True,
    }


def build_failure_memory_prompt(*, question: str, episodes: List[Dict[str, Any]]) -> str:
    return f"""You are summarizing cumulative failure memory for a SWE-bench patch-repair workflow.

Problem statement:
{question}

Failure episodes observed so far:
{json.dumps(episodes, ensure_ascii=False, indent=2)}

Goal:
- Summarize stable failure knowledge from the baseline failed record plus all failed replay attempts so far.
- The output will be used only to guide the next Step6 intervention.
- Focus on repeated unresolved patch outcomes, repeated failed reasoning/tool paths, and repeated failure modes.
- Convert that memory into explicit negative constraints and positive requirements for the next intervention.
- When possible, phrase failed patch memory as a disproven patch hypothesis or patch family, not just a generic evaluation status.
- The summary should help prevent the next intervention from regenerating the same failed patch direction.

Output requirements:
- Return strict JSON only.
- Do not recommend a candidate step.
- Do not restate the whole trajectory.
- Keep constraints actionable and concise.

Expected JSON schema:
{{
  "failed_patch_memory": [
    {{
      "episode": "record or round_xx",
      "evaluation_status": "status string",
      "failure_reason": "short reason",
      "patch_sha": "sha if available",
      "reason": "why this unresolved pattern matters"
    }}
  ],
  "failed_path_memory": [
    {{
      "episode": "record or round_xx",
      "host": "github/docker/pytest/...",
      "query": "test/module/path if available",
      "reason": "why this path should be avoided or changed"
    }}
  ],
  "failure_mode_memory": [
    {{
      "episode": "record or round_xx",
      "mode": "patch_no_effect/no_patch/runtime_failure/test_failure_persists/timeout/other",
      "reason": "why this mode matters for the next intervention"
    }}
  ],
  "derived_constraints": {{
    "negative_constraints": [
      "Do not repeat specific failed patch/path/mode"
    ],
    "positive_requirements": [
      "Concrete requirement for the next intervention"
    ]
  }}
}}"""


def summarize_swe_failure_memory(
    *,
    baseline_semantic_payload: Dict[str, Any],
    record_result: Dict[str, Any] | None,
    output_root: str | Path,
    question: str,
    model: str | None = None,
) -> Dict[str, Any]:
    episodes = collect_swe_failure_episodes(
        baseline_semantic_payload=baseline_semantic_payload,
        record_result=record_result,
        output_root=output_root,
    )
    resolved_model = _resolve_failure_memory_model(model)
    client = make_openai_client()
    prompt = build_failure_memory_prompt(question=question, episodes=episodes)
    try:
        response = chat_once_json_detailed(
            client=client,
            model=resolved_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You build cumulative failure memory for future SWE patch interventions. "
                        "Return strict JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=2200,
        )
        response["model"] = resolved_model
        normalized = _normalize_failure_memory(response, episodes=episodes)
    except Exception as exc:
        normalized = _heuristic_failure_memory(
            episodes=episodes,
            model=resolved_model,
            error=f"{type(exc).__name__}: {exc}",
        )
    normalized["episodes"] = episodes
    normalized["prompt"] = prompt
    return normalized
