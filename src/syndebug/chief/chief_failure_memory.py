from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

from syndebug.chief.gaia_answer_eval import evaluate_history_answer, extract_final_answer_from_history_json
from syndebug.chief.llm_utils import chat_once_json_detailed, make_openai_client


FAILURE_MEMORY_MAX_HISTORY_STEPS = 16
FAILURE_MEMORY_MAX_STEP_CHARS = 900
FAILURE_MEMORY_MAX_TOTAL_CHARS = 9000

_KNOWN_PATH_MARKERS = {
    "bing": "bing",
    "duckduckgo": "duckduckgo",
    "youtube": "youtube",
    "doczz": "doczz",
    "wikipedia": "wikipedia",
    "github": "github",
}


def _compact_text(text: str, limit: int) -> str:
    value = str(text or "").strip()
    if limit <= 0 or len(value) <= limit:
        return value
    return value[: max(0, limit - 15)].rstrip() + "\n...[truncated]"


def _history_excerpt(payload: Dict[str, Any]) -> str:
    rows = payload.get("history")
    if not isinstance(rows, list):
        return ""
    compact_rows = [row for row in rows if isinstance(row, dict)]
    compact_rows = compact_rows[-FAILURE_MEMORY_MAX_HISTORY_STEPS:]
    blocks: List[str] = []
    total = 0
    for row in compact_rows:
        step_idx = row.get("step_idx")
        role = str(row.get("role") or "unknown").strip()
        content = _compact_text(str(row.get("content") or ""), FAILURE_MEMORY_MAX_STEP_CHARS)
        block = f"[step {step_idx} | role {role}]\n{content}"
        if total + len(block) > FAILURE_MEMORY_MAX_TOTAL_CHARS:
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
        r'search(?:ing)?\s+for\s+["\']([^"\']{3,180})["\']',
        r"search(?:ing)?\s+for\s+([^\n]{3,180})",
    ]
    seen: set[str] = set()
    for pattern in patterns:
        for match in re.findall(pattern, text or "", flags=re.IGNORECASE):
            query = re.sub(r"\s+", " ", str(match or "")).strip(" .,:;\"'`")
            if len(query) < 3:
                continue
            normalized = query.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            candidates.append(query)
    return candidates[:6]


def _detect_failure_modes(*, final_answer: str, replay_status: str, runtime_error: str, termination_message: str, history_excerpt: str) -> List[str]:
    modes: List[str] = []
    lowered = " \n".join(
        [
            str(final_answer or "").lower(),
            str(replay_status or "").lower(),
            str(runtime_error or "").lower(),
            str(termination_message or "").lower(),
            str(history_excerpt or "").lower(),
        ]
    )
    if "max rounds reached" in lowered:
        modes.append("loop_exhaustion")
    if "timeout" in lowered or "timed out" in lowered:
        modes.append("timeout")
    if "connection" in lowered or "bad gateway" in lowered or "service unavailable" in lowered:
        modes.append("connection_failure")
    if "json" in lowered and "parse" in lowered:
        modes.append("json_parse_failure")
    if "error" in lowered and "browser" in lowered:
        modes.append("browser_failure")
    if "challenge" in lowered or "captcha" in lowered or "cookie" in lowered:
        modes.append("web_blocking")
    return modes


def _episode_payload(
    *,
    label: str,
    episode_type: str,
    history_json_path: str | Path | None,
    semantic_payload: Dict[str, Any] | None,
    run_label: str,
    run_dir: str | Path,
    replay_status: str = "",
    runtime_error: str = "",
    termination_message: str = "",
    replay_completed: bool | None = None,
) -> Dict[str, Any]:
    history_path = Path(history_json_path).resolve() if history_json_path else None
    final_answer = extract_final_answer_from_history_json(history_path) if history_path and history_path.exists() else ""
    evaluation = (
        evaluate_history_answer(
            history_json_path=history_path,
            run_label=run_label,
            run_dir=run_dir,
            judge_model=os.getenv("CHIEF_ANSWER_JUDGE_MODEL") or os.getenv("CHIEF_STEP6_MODEL") or os.getenv("CHIEF_MODEL") or os.getenv("OPENAI_MODEL"),
            enable_llm_judge=False,
        )
        if history_path and history_path.exists()
        else {"ground_truth": "", "answer_correct": False, "match_method": "missing_history_json"}
    )
    excerpt = _history_excerpt(semantic_payload or {})
    path_text = "\n".join(
        [
            excerpt,
            str(runtime_error or ""),
            str(termination_message or ""),
            str(final_answer or ""),
        ]
    )
    return {
        "label": label,
        "episode_type": episode_type,
        "history_json_path": str(history_path) if history_path else "",
        "replay_status": replay_status,
        "replay_completed": replay_completed,
        "final_answer": final_answer,
        "ground_truth": str(evaluation.get("ground_truth") or ""),
        "answer_correct": bool(evaluation.get("answer_correct")),
        "match_method": str(evaluation.get("match_method") or ""),
        "runtime_error": str(runtime_error or ""),
        "termination_message": str(termination_message or ""),
        "path_hints": {
            "hosts": _extract_urls(path_text),
            "queries": _extract_query_hints(path_text),
        },
        "failure_modes": _detect_failure_modes(
            final_answer=final_answer,
            replay_status=replay_status,
            runtime_error=runtime_error,
            termination_message=termination_message,
            history_excerpt=excerpt,
        ),
        "history_excerpt": excerpt,
    }


def _round_dirs(output_root: str | Path) -> Iterable[Path]:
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


def _load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_semantic_payload(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"question": "", "ground_truth": "", "history": []}
    return _load_json(path)


def collect_failure_episodes(
    *,
    run_label: str,
    run_dir: str | Path,
    baseline_history_json_path: str | Path,
    baseline_semantic_payload: Dict[str, Any],
    output_root: str | Path,
) -> List[Dict[str, Any]]:
    episodes = [
        _episode_payload(
            label="record",
            episode_type="record_failure",
            history_json_path=baseline_history_json_path,
            semantic_payload=baseline_semantic_payload,
            run_label=run_label,
            run_dir=run_dir,
            replay_status="record_failure",
            replay_completed=None,
        )
    ]

    for round_dir in _round_dirs(output_root):
        replay_result_path = round_dir / "replay_result.json"
        if not replay_result_path.exists():
            continue
        replay_result = _load_json(replay_result_path)
        if bool(replay_result.get("answer_correct")):
            continue
        semantic_path = round_dir / "replay_runtime_semantic_history.json"
        semantic_payload = _load_semantic_payload(semantic_path)
        episodes.append(
            _episode_payload(
                label=round_dir.name,
                episode_type="failed_replay",
                history_json_path=replay_result.get("history_json"),
                semantic_payload=semantic_payload,
                run_label=run_label,
                run_dir=run_dir,
                replay_status=str(replay_result.get("status") or ""),
                runtime_error=str(replay_result.get("runtime_error") or ""),
                termination_message=str(replay_result.get("termination_message") or ""),
                replay_completed=bool(replay_result.get("replay_completed")),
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
        raise RuntimeError("Missing model for failure memory summarization")
    return str(resolved).strip()


def _normalize_failure_memory(raw: Dict[str, Any], *, episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    parsed = raw.get("parsed") if isinstance(raw.get("parsed"), dict) else {}
    wrong_answer_memory = parsed.get("wrong_answer_memory")
    failed_path_memory = parsed.get("failed_path_memory")
    failure_mode_memory = parsed.get("failure_mode_memory")
    derived_constraints = parsed.get("derived_constraints")

    if not isinstance(wrong_answer_memory, list):
        wrong_answer_memory = []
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
        "wrong_answer_memory": wrong_answer_memory,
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
    wrong_answer_memory: List[Dict[str, Any]] = []
    failed_path_memory: List[Dict[str, Any]] = []
    failure_mode_memory: List[Dict[str, Any]] = []
    negative_constraints: List[str] = []
    positive_requirements: List[str] = []

    seen_wrong_answers: set[str] = set()
    seen_paths: set[tuple[str, str, str]] = set()
    seen_modes: set[tuple[str, str]] = set()

    for episode in episodes:
        label = str(episode.get("label") or "")
        final_answer = str(episode.get("final_answer") or "").strip()
        if final_answer and final_answer not in seen_wrong_answers:
            seen_wrong_answers.add(final_answer)
            wrong_answer_memory.append(
                {
                    "value": final_answer,
                    "episode": label,
                    "reason": "Previously observed failed answer.",
                }
            )
            negative_constraints.append(f"Do not return the failed answer `{final_answer}` again.")

        path_hints = episode.get("path_hints") if isinstance(episode.get("path_hints"), dict) else {}
        hosts = [str(item).strip() for item in (path_hints.get("hosts") or []) if str(item).strip()]
        queries = [str(item).strip() for item in (path_hints.get("queries") or []) if str(item).strip()]
        host = hosts[0] if hosts else ""
        query = queries[0] if queries else ""
        path_key = (label, host, query)
        if (host or query) and path_key not in seen_paths:
            seen_paths.add(path_key)
            failed_path_memory.append(
                {
                    "episode": label,
                    "host": host,
                    "query": query,
                    "tool_or_agent": "",
                    "reason": "Previously observed failed path.",
                }
            )
            if host:
                negative_constraints.append(f"Do not send the next intervention back to failed host `{host}`.")
            if query:
                negative_constraints.append(f"Do not reuse failed query `{query}` without changing the retrieval path.")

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
                    "reason": "Previously observed failure mode.",
                }
            )
            if mode_text == "loop_exhaustion":
                positive_requirements.append("Stop the current failed loop and take one concrete alternative action immediately.")
            elif mode_text == "timeout":
                positive_requirements.append("Prefer a shorter, more direct action path instead of repeating long retrieval loops.")
            elif mode_text == "browser_failure":
                positive_requirements.append("Avoid depending on fragile browser-state-only actions if a simpler alternative exists.")
            elif mode_text == "connection_failure":
                positive_requirements.append("Avoid previously unstable network paths and prefer a more reliable fallback route.")

    if not positive_requirements:
        positive_requirements.append("The next intervention must force one concrete corrective action instead of abstract replanning.")

    return {
        "model": model,
        "episodes_analyzed": len(episodes),
        "wrong_answer_memory": wrong_answer_memory,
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


def build_failure_memory_prompt(*, question: str, ground_truth: str, episodes: List[Dict[str, Any]]) -> str:
    _ = ground_truth
    return f"""You are summarizing cumulative failure memory for a GAIA replay intervention workflow.

Task:
{question}

Failure episodes observed so far:
{json.dumps(episodes, ensure_ascii=False, indent=2)}

Goal:
- Summarize stable failure knowledge from the baseline failure plus all failed replay attempts so far.
- The output will be used only to guide the next Step6 intervention.
- Focus on repeated wrong answers, repeated failed paths, and repeated failure modes.
- Convert that memory into explicit negative constraints and positive requirements for the next intervention.

Output requirements:
- Return strict JSON only.
- Do not recommend a candidate step.
- Do not restate the whole trajectory.
- Keep constraints actionable and concise.

Expected JSON schema:
{{
  "wrong_answer_memory": [
    {{
      "value": "wrong answer or wrong numeric result",
      "episode": "record or round_xx",
      "reason": "why it is part of the stable failure memory"
    }}
  ],
  "failed_path_memory": [
    {{
      "episode": "record or round_xx",
      "host": "bing",
      "query": "query if available",
      "tool_or_agent": "tool/agent if available",
      "reason": "why this path should be avoided or changed"
    }}
  ],
  "failure_mode_memory": [
    {{
      "episode": "record or round_xx",
      "mode": "loop_exhaustion/timeout/browser_failure/connection_failure/wrong_answer_repetition/other",
      "reason": "why this mode matters for the next intervention"
    }}
  ],
  "derived_constraints": {{
    "negative_constraints": [
      "Do not repeat specific wrong answer/path/mode"
    ],
    "positive_requirements": [
      "Concrete requirement for the next intervention"
    ]
  }}
}}"""


def summarize_failure_memory(
    *,
    run_label: str,
    run_dir: str | Path,
    baseline_history_json_path: str | Path,
    baseline_semantic_payload: Dict[str, Any],
    output_root: str | Path,
    question: str,
    ground_truth: str,
    model: str | None = None,
) -> Dict[str, Any]:
    episodes = collect_failure_episodes(
        run_label=run_label,
        run_dir=run_dir,
        baseline_history_json_path=baseline_history_json_path,
        baseline_semantic_payload=baseline_semantic_payload,
        output_root=output_root,
    )
    resolved_model = _resolve_failure_memory_model(model)
    client = make_openai_client()
    prompt = build_failure_memory_prompt(question=question, ground_truth=ground_truth, episodes=episodes)
    try:
        response = chat_once_json_detailed(
            client=client,
            model=resolved_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You build cumulative failure memory for future interventions. "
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
