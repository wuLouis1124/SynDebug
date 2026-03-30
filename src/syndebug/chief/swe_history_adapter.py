from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def load_trajectory(path: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        trajectory = payload.get("trajectory")
        if isinstance(trajectory, list):
            return [item for item in trajectory if isinstance(item, dict)]
    return []


def _compact_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _truncate(text: str, limit: int = 1200) -> str:
    value = _compact_whitespace(text)
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."


def _safe_json(value: Any, limit: int = 1200) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        text = str(value)
    return _truncate(text, limit=limit)


def _split_lines(text: Any) -> List[str]:
    raw = "" if text is None else str(text)
    return [line.rstrip() for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]


def _join_lines(lines: List[str], *, max_lines: int = 18, max_chars: int = 1600) -> str:
    kept: List[str] = []
    used = 0
    for line in lines:
        clean = line.rstrip()
        if not clean:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        addition = len(clean) + (1 if kept else 0)
        if len(kept) >= max_lines or used + addition > max_chars:
            break
        kept.append(clean)
        used += addition
    while kept and kept[-1] == "":
        kept.pop()
    text = "\n".join(kept).strip()
    if not text:
        return "NONE"
    source_nonempty = [line for line in lines if line.strip()]
    if len(source_nonempty) > len([line for line in kept if line.strip()]) or len(text) >= max_chars:
        if len(text) + 16 <= max_chars:
            return text + "\n...[filtered]"
        return text[: max(0, max_chars - 13)].rstrip() + "...[filtered]"
    return text


def _dedupe_preserve_order(values: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for value in values:
        clean = value.strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        out.append(clean)
    return out


def _extract_issue_statement(text: str) -> str:
    match = re.search(r"<issue_statement>\s*(.*?)\s*</issue_statement>", text, flags=re.DOTALL | re.IGNORECASE)
    value = match.group(1) if match else text
    lines = [line.strip() for line in _split_lines(value) if line.strip()]
    if not lines:
        return "NONE"
    headline = lines[0]
    salient = [
        line
        for line in lines[1:]
        if "separability_matrix" in line or "array([" in line or line.startswith(">>>")
    ]
    merged = [f"Issue: {headline}"] + salient[:4]
    return _join_lines(merged, max_lines=6, max_chars=900)


def _extract_listing_names(text: str) -> List[str]:
    names: List[str] = []
    for line in _split_lines(text):
        parts = line.split()
        if len(parts) >= 9 and re.match(r"^[\-dlcbsp]", parts[0]):
            names.append(parts[-1])
    return _dedupe_preserve_order(names)


def _looks_like_listing(text: str, action: str) -> bool:
    action_norm = (action or "").strip().lower()
    names = _extract_listing_names(text)
    return "ls" in action_norm or len(names) >= 6


def _summarize_listing(text: str) -> str:
    names = _extract_listing_names(text)
    if not names:
        return _join_lines(_split_lines(text), max_lines=10, max_chars=700)
    preview = ", ".join(names[:18])
    suffix = "" if len(names) <= 18 else ", ..."
    return f"Directory entries: {preview}{suffix}"


def _looks_like_search_output(text: str, action: str) -> bool:
    action_norm = (action or "").strip().lower()
    if any(token in action_norm for token in ("grep", "rg ", "findstr", "git grep")):
        return True
    matched = [line for line in _split_lines(text) if re.match(r"^[^:\n]+\:\d+", line.strip())]
    return len(matched) >= 3


def _summarize_search_output(text: str) -> str:
    matches = [line.strip() for line in _split_lines(text) if re.match(r"^[^:\n]+\:\d+", line.strip())]
    return _join_lines(_dedupe_preserve_order(matches), max_lines=18, max_chars=1400)


def _looks_like_test_output(text: str, action: str) -> bool:
    action_norm = (action or "").strip().lower()
    if "pytest" in action_norm or "unittest" in action_norm:
        return True
    lowered = text.lower()
    return "short test summary info" in lowered or "=== fail" in lowered or "failed " in lowered


def _summarize_test_output(text: str) -> str:
    lines = [line.strip() for line in _split_lines(text) if line.strip()]
    progress = [
        line
        for line in lines
        if "collected " in line or re.search(r"\[\s*\d+%\]|\b\d+%\b", line)
    ]
    failed_cases = [line for line in lines if line.startswith("FAILED ") or line.startswith("ERROR ")]
    error_signals = [
        line
        for line in lines
        if line.startswith("E   ")
        or "Error:" in line
        or "Exception:" in line
        or "Warning:" in line
    ]
    summary_tail = [
        line
        for line in lines
        if line.startswith("===")
        or "failed" in line.lower()
        or "passed" in line.lower()
        or "warnings" in line.lower()
    ]
    sections: List[str] = []
    if progress:
        sections.append("Progress:\n" + "\n".join(_dedupe_preserve_order(progress[-2:])))
    if failed_cases:
        sections.append("Failed tests:\n" + "\n".join(_dedupe_preserve_order(failed_cases)[:10]))
    if error_signals:
        sections.append("Key errors:\n" + "\n".join(_dedupe_preserve_order(error_signals)[:8]))
    if summary_tail:
        sections.append("Summary:\n" + "\n".join(_dedupe_preserve_order(summary_tail[-4:])))
    if not sections:
        return _join_lines(lines, max_lines=16, max_chars=1200)
    return _join_lines("\n\n".join(sections).splitlines(), max_lines=24, max_chars=1800)


def _looks_like_traceback(text: str) -> bool:
    lowered = text.lower()
    return "traceback (most recent call last):" in lowered or len(re.findall(r"\b[A-Za-z_]+Error:", text)) >= 1


def _summarize_traceback(text: str) -> str:
    lines = [line.rstrip() for line in _split_lines(text) if line.strip()]
    frames = [
        line.strip()
        for line in lines
        if line.lstrip().startswith('File "') and "site-packages" not in line
    ]
    final_errors = [
        line.strip()
        for line in lines
        if re.search(r"\b[A-Za-z_]+(?:Error|Exception|Warning):", line)
    ]
    sections: List[str] = []
    if frames:
        sections.append("Relevant frames:\n" + "\n".join(frames[-4:]))
    if final_errors:
        sections.append("Final error:\n" + "\n".join(_dedupe_preserve_order(final_errors)[-3:]))
    if not sections:
        return _join_lines(lines, max_lines=14, max_chars=1200)
    return _join_lines("\n\n".join(sections).splitlines(), max_lines=18, max_chars=1400)


def _looks_like_code_dump(text: str, action: str) -> bool:
    action_norm = (action or "").strip().lower()
    if any(token in action_norm for token in ("sed -n", "cat ", "python - <<", "python -c")):
        code_hits = sum(
            1
            for line in _split_lines(text)
            if line.lstrip().startswith(("def ", "class ", "import ", "from ", "return ", "if ", "for "))
        )
        return code_hits >= 3
    return False


def _summarize_code_dump(text: str) -> str:
    lines = [line.rstrip() for line in _split_lines(text)]
    selected: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("def ", "class ", "import ", "from ", "return ", "if ", "elif ", "else:", "raise ")):
            selected.append(stripped)
            continue
        if any(token in stripped for token in ("_cstack", "separability_matrix", "_coord_matrix", "CompoundModel", "Mapping", "np.")):
            selected.append(stripped)
    if not selected:
        return _join_lines(lines, max_lines=22, max_chars=1800)
    return _join_lines(_dedupe_preserve_order(selected), max_lines=26, max_chars=1800)


def _semanticize_observation(text: Any, *, action: str = "") -> str:
    raw = _flatten_content(text)
    if not raw:
        return "NONE"
    if _looks_like_test_output(raw, action):
        return _summarize_test_output(raw)
    if _looks_like_traceback(raw):
        return _summarize_traceback(raw)
    if _looks_like_listing(raw, action):
        return _summarize_listing(raw)
    if _looks_like_search_output(raw, action):
        return _summarize_search_output(raw)
    if _looks_like_code_dump(raw, action):
        return _summarize_code_dump(raw)
    return _join_lines(_split_lines(raw), max_lines=18, max_chars=1400)


def _message_content_text(message: Dict[str, Any]) -> str:
    content = _flatten_content(message.get("content"))
    if not content and "text" in message:
        content = _flatten_content(message.get("text"))
    return content


def _summarize_message_for_input(message: Dict[str, Any]) -> str:
    role = str(message.get("role") or message.get("type") or "message").strip() or "message"
    content = _message_content_text(message)
    if not content:
        return ""
    if role == "system":
        return ""
    if role == "user" and content.lstrip().startswith("OBSERVATION:"):
        observation = content.split("OBSERVATION:", 1)[1].strip()
        return f"user observation: {_semanticize_observation(observation)}"
    if role == "user" and "<issue_statement>" in content:
        return _extract_issue_statement(content)
    if role == "assistant":
        return f"previous assistant output: {_join_lines(_split_lines(content), max_lines=8, max_chars=700)}"
    return f"{role}: {_join_lines(_split_lines(content), max_lines=8, max_chars=700)}"


def extract_request_focus_text(request: Dict[str, Any]) -> str:
    if not isinstance(request, dict):
        return _join_lines(_split_lines(_flatten_content(request)), max_lines=10, max_chars=800)
    messages = request.get("messages")
    if not isinstance(messages, list):
        return _join_lines(_split_lines(extract_request_text(request)), max_lines=10, max_chars=800)
    non_system = [message for message in messages if isinstance(message, dict) and str(message.get("role") or "").strip() != "system"]
    if not non_system:
        return "NONE"
    focused = [_summarize_message_for_input(message) for message in non_system[-3:]]
    focused = [item for item in focused if item]
    return _join_lines("\n\n".join(focused).splitlines(), max_lines=14, max_chars=1200)


def _flatten_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            text = _flatten_content(item)
            if text:
                parts.append(text)
        return "\n".join(parts).strip()
    if isinstance(value, dict):
        for key in ("text", "content", "output_text", "input_text", "value"):
            if key in value:
                text = _flatten_content(value.get(key))
                if text:
                    return text
        if "message" in value:
            text = _flatten_content(value.get("message"))
            if text:
                return text
        if "choices" in value and isinstance(value["choices"], list) and value["choices"]:
            text = _flatten_content(value["choices"][0])
            if text:
                return text
        if "delta" in value:
            text = _flatten_content(value.get("delta"))
            if text:
                return text
    return _safe_json(value, limit=1200)


def _message_list_to_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return _flatten_content(messages)
    parts: List[str] = []
    for item in messages:
        if isinstance(item, dict):
            role = str(item.get("role") or item.get("type") or "message").strip()
            content = _flatten_content(item.get("content"))
            if not content and "text" in item:
                content = _flatten_content(item.get("text"))
            if content:
                parts.append(f"{role}: {content}")
        else:
            text = _flatten_content(item)
            if text:
                parts.append(text)
    return "\n".join(parts).strip()


def extract_request_text(request: Dict[str, Any]) -> str:
    if not isinstance(request, dict):
        return _flatten_content(request)
    messages = request.get("messages")
    if isinstance(messages, list):
        return _message_list_to_text(messages)
    params = request.get("params")
    if isinstance(params, dict):
        if isinstance(params.get("messages"), list):
            return _message_list_to_text(params.get("messages"))
        for key in ("prompt", "input", "query"):
            if key in params:
                text = _flatten_content(params.get(key))
                if text:
                    return text
    for key in ("input", "prompt", "query"):
        if key in request:
            text = _flatten_content(request.get(key))
            if text:
                return text
    return _safe_json(request, limit=1600)


def extract_response_text(response: Any) -> str:
    if isinstance(response, dict):
        if "choices" in response and isinstance(response["choices"], list) and response["choices"]:
            first = response["choices"][0]
            if isinstance(first, dict):
                if "message" in first:
                    text = _flatten_content(first["message"])
                    if text:
                        return text
                if "delta" in first:
                    text = _flatten_content(first["delta"])
                    if text:
                        return text
                text = _flatten_content(first)
                if text:
                    return text
        for key in ("output_text", "content", "text", "message", "output"):
            if key in response:
                text = _flatten_content(response.get(key))
                if text:
                    return text
    return _flatten_content(response) or _safe_json(response, limit=1600)


def _trajectory_query_text(step: Dict[str, Any]) -> str:
    query = step.get("query")
    return _message_list_to_text(query) if isinstance(query, list) else _flatten_content(query)


def _trajectory_response_hint(step: Dict[str, Any]) -> str:
    parts = [
        _flatten_content(step.get("response")),
        _flatten_content(step.get("thought")),
        _flatten_content(step.get("action")),
    ]
    return "\n".join(part for part in parts if part).strip()


def _similarity(a: str, b: str) -> float:
    left = _compact_whitespace(a).lower()
    right = _compact_whitespace(b).lower()
    if not left or not right:
        return 0.0
    return SequenceMatcher(a=left, b=right).ratio()


def _anchor_score(step: Dict[str, Any], llm_event: Dict[str, Any]) -> float:
    query_text = _trajectory_query_text(step)
    response_hint = _trajectory_response_hint(step)
    request_text = extract_request_text(llm_event.get("request") or {})
    response_text = extract_response_text(llm_event.get("response"))
    query_score = _similarity(query_text, request_text)
    response_score = _similarity(response_hint, response_text)
    return 0.6 * query_score + 0.4 * response_score


def build_step_alignment(*, llm_events: List[Dict[str, Any]], trajectory_steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not llm_events:
        return []

    if not trajectory_steps:
        return [
            {
                "semantic_index": idx,
                "trajectory_step_id": None,
                "llm_span": [int(event.get("step_idx", idx))],
                "anchor_llm_step": int(event.get("step_idx", idx)),
                "alignment_confidence": 1.0,
            }
            for idx, event in enumerate(llm_events)
        ]

    if len(trajectory_steps) > len(llm_events):
        trajectory_steps = trajectory_steps[: len(llm_events)]

    alignments: List[Dict[str, Any]] = []
    pointer = 0
    total_events = len(llm_events)
    total_steps = len(trajectory_steps)

    for traj_idx, step in enumerate(trajectory_steps):
        if pointer >= total_events:
            break
        remaining_steps = total_steps - traj_idx
        remaining_events = total_events - pointer
        max_end = total_events - (remaining_steps - 1) - 1
        if traj_idx == total_steps - 1:
            best_end = total_events - 1
            best_score = _anchor_score(step, llm_events[best_end])
        else:
            best_end = pointer
            best_score = -1.0
            for candidate_end in range(pointer, max_end + 1):
                score = _anchor_score(step, llm_events[candidate_end])
                if score > best_score or (score == best_score and candidate_end > best_end):
                    best_score = score
                    best_end = candidate_end
            target_span_size = max(1, round(remaining_events / max(1, remaining_steps)))
            fallback_end = min(max_end, pointer + target_span_size - 1)
            if best_score < 0.05:
                best_end = fallback_end
                best_score = _anchor_score(step, llm_events[best_end])

        span_events = llm_events[pointer : best_end + 1]
        llm_span = [int(event.get("step_idx", pointer + offset)) for offset, event in enumerate(span_events)]
        anchor_llm_step = llm_span[-1]
        alignments.append(
            {
                "semantic_index": len(alignments),
                "trajectory_step_id": traj_idx,
                "llm_span": llm_span,
                "anchor_llm_step": anchor_llm_step,
                "alignment_confidence": round(max(0.0, min(1.0, best_score)), 4),
            }
        )
        pointer = best_end + 1

    if pointer < total_events and alignments:
        extra = [int(event.get("step_idx", pointer + idx)) for idx, event in enumerate(llm_events[pointer:])]
        alignments[-1]["llm_span"].extend(extra)
        alignments[-1]["anchor_llm_step"] = alignments[-1]["llm_span"][-1]

    return alignments


def _trajectory_step_by_id(trajectory_steps: List[Dict[str, Any]], step_id: int | None) -> Dict[str, Any]:
    if step_id is None or step_id < 0 or step_id >= len(trajectory_steps):
        return {}
    return trajectory_steps[step_id]


def _llm_event_by_step(llm_lookup: Dict[int, Dict[str, Any]], step_id: int) -> Dict[str, Any]:
    return llm_lookup.get(step_id, {})


def _aux_llm_calls_text(llm_span: List[int], anchor_step: int, llm_lookup: Dict[int, Dict[str, Any]]) -> str:
    aux_parts: List[str] = []
    for step_id in llm_span:
        if step_id == anchor_step:
            continue
        event = _llm_event_by_step(llm_lookup, step_id)
        request_text = extract_request_focus_text(event.get("request") or {})
        response_text = _join_lines(_split_lines(extract_response_text(event.get("response"))), max_lines=6, max_chars=420)
        aux_parts.append(f"step {step_id}: request={request_text} | response={response_text}")
    return "\n".join(aux_parts).strip() or "NONE"


def _content_from_alignment(*, alignment: Dict[str, Any], trajectory_steps: List[Dict[str, Any]], llm_lookup: Dict[int, Dict[str, Any]]) -> str:
    trajectory_step = _trajectory_step_by_id(trajectory_steps, alignment.get("trajectory_step_id"))
    anchor_step = int(alignment["anchor_llm_step"])
    anchor_event = _llm_event_by_step(llm_lookup, anchor_step)

    request_text = extract_request_focus_text(anchor_event.get("request") or {})
    response_text = _join_lines(_split_lines(extract_response_text(anchor_event.get("response"))), max_lines=10, max_chars=1200)
    thought = _join_lines(_split_lines(_flatten_content(trajectory_step.get("thought"))), max_lines=10, max_chars=1000)
    action = _join_lines(_split_lines(_flatten_content(trajectory_step.get("action"))), max_lines=8, max_chars=800)
    observation = _semanticize_observation(trajectory_step.get("observation"), action=_flatten_content(trajectory_step.get("action")))
    state = _join_lines(_split_lines(_safe_json(trajectory_step.get("state") or {}, limit=1000)), max_lines=6, max_chars=500)
    aux_calls = _aux_llm_calls_text(alignment.get("llm_span") or [], anchor_step, llm_lookup)

    return (
        "[INPUT]\n"
        f"{request_text or 'NONE'}\n\n"
        "[MODEL_OUTPUT]\n"
        f"{response_text or 'NONE'}\n\n"
        "[THOUGHT]\n"
        f"{thought}\n\n"
        "[ACTION]\n"
        f"{action}\n\n"
        "[OBSERVATION]\n"
        f"{observation}\n\n"
        "[STATE]\n"
        f"{state}\n\n"
        "[AUX_LLM_CALLS]\n"
        f"{aux_calls}"
    )


def build_swe_semantic_payload(*, llm_events: List[Dict[str, Any]], trajectory_steps: List[Dict[str, Any]], question: str, ground_truth: str = "", default_role: str = "SWEAgent") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    llm_lookup = {
        int(event.get("step_idx", idx)): event
        for idx, event in enumerate(llm_events)
        if isinstance(event, dict)
    }
    alignments = build_step_alignment(llm_events=llm_events, trajectory_steps=trajectory_steps)

    history: List[Dict[str, Any]] = []
    for alignment in alignments:
        anchor_step = int(alignment["anchor_llm_step"])
        anchor_event = llm_lookup.get(anchor_step, {})
        role = str(((anchor_event.get("meta") or {}).get("target")) or default_role).strip() or default_role
        history.append(
            {
                "step_idx": anchor_step,
                "role": role,
                "content": _content_from_alignment(
                    alignment=alignment,
                    trajectory_steps=trajectory_steps,
                    llm_lookup=llm_lookup,
                ),
            }
        )

    payload = {
        "question": str(question or "").strip(),
        "ground_truth": str(ground_truth or "").strip(),
        "history": history,
    }
    alignment_payload = {
        "question": str(question or "").strip(),
        "history_count": len(history),
        "alignments": alignments,
    }
    return payload, alignment_payload


def build_swe_semantic_log(*, llm_log_path: str | Path, trajectory_path: str | Path, output_path: str | Path, alignment_output_path: str | Path, question: str, ground_truth: str = "", default_role: str = "SWEAgent") -> Dict[str, Any]:
    llm_events = load_jsonl(llm_log_path)
    trajectory_steps = load_trajectory(trajectory_path)
    payload, alignment_payload = build_swe_semantic_payload(
        llm_events=llm_events,
        trajectory_steps=trajectory_steps,
        question=question,
        ground_truth=ground_truth,
        default_role=default_role,
    )
    output_path = Path(output_path)
    alignment_output_path = Path(alignment_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    alignment_output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    alignment_output_path.write_text(json.dumps(alignment_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
