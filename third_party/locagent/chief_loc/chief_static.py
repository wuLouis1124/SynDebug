from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from chief_loc.step6_local_oracle import (
    build_locagent_step6_context,
    build_locagent_step6_prompt,
)
from chief_loc.path_utils import relativize_payload
from util.cost_analysis import calc_cost
from util.env_loader import load_project_env

load_project_env()

MODEL_NAME: str | None = None
STEP6_MODEL_NAME: str | None = None
client: OpenAI | None = None
step6_client: OpenAI | None = None


def _empty_usage() -> dict[str, Any]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost($)": 0.0,
    }


def _safe_cost(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    try:
        return float(calc_cost(model_name, prompt_tokens, completion_tokens))
    except Exception:
        return 0.0


def _usage_from_response(resp: Any, model_name: str) -> dict[str, Any]:
    usage = getattr(resp, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
    total_tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage is not None else (prompt_tokens + completion_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost($)": round(_safe_cost(model_name, prompt_tokens, completion_tokens), 5),
    }


def _merge_usage_blocks(*blocks: Any) -> dict[str, Any]:
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    cost = 0.0
    for block in blocks:
        if not isinstance(block, dict):
            continue
        prompt_tokens += int(block.get("prompt_tokens", 0) or 0)
        completion_tokens += int(block.get("completion_tokens", 0) or 0)
        total_tokens += int(block.get("total_tokens", 0) or 0)
        cost += float(block.get("cost($)", 0.0) or 0.0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost($)": round(cost, 5),
    }


def _safe_filename_token(text: str, default: str = "item") -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip())
    token = token.strip("._-")
    return token or default


def normalize_step(value: Any) -> int | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    step_match = re.fullmatch(r"step(\d+)", raw, flags=re.IGNORECASE)
    if step_match:
        return int(step_match.group(1))
    try:
        return int(float(raw))
    except Exception:
        return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _safe_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return False


def _compact_text_block(text: str, max_chars: int) -> str:
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return ""
    text = re.sub(r"(?is)data:image/[a-z0-9.+-]+;base64,[a-z0-9+/=\s]+", "[IMAGE_BLOB_REMOVED]", text)
    text = re.sub(r"[A-Za-z0-9+/]{800,}={0,2}", "[LONG_BLOB_REMOVED]", text)
    text = text.replace("\x00", "")
    if max_chars is not None and max_chars > 0 and len(text) > max_chars:
        head = int(max_chars * 0.65)
        tail = max_chars - head - len("\n...[TRUNCATED]...\n")
        if tail < 0:
            tail = 0
        text = text[:head] + "\n...[TRUNCATED]...\n" + (text[-tail:] if tail > 0 else "")
    return text


def _compact_history(
    history: list[dict[str, Any]],
    *,
    max_steps: int,
    max_content_chars: int,
    max_total_chars: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(history, list):
        return [], {
            "enabled": True,
            "original_steps": 0,
            "used_steps": 0,
            "original_total_chars": 0,
            "used_total_chars": 0,
        }

    original_steps = len(history)
    original_total_chars = sum(len(str(item.get("content", ""))) for item in history if isinstance(item, dict))
    selected = history
    if isinstance(max_steps, int) and max_steps > 0 and len(history) > max_steps:
        if max_steps >= 8:
            head = 3
            tail = max_steps - head
            selected = history[:head] + history[-tail:]
        else:
            selected = history[-max_steps:]

    compacted: list[dict[str, Any]] = []
    used_total_chars = 0
    total_budget = max_total_chars if isinstance(max_total_chars, int) and max_total_chars > 0 else None
    for item in selected:
        if not isinstance(item, dict):
            continue
        out = dict(item)
        content = _compact_text_block(str(out.get("content", "")), max_content_chars)
        if total_budget is not None:
            remain = total_budget - used_total_chars
            if remain <= 0:
                break
            if len(content) > remain:
                if remain > len("\n...[TOTAL_TRUNCATED]...\n"):
                    content = content[: remain - len("\n...[TOTAL_TRUNCATED]...\n")] + "\n...[TOTAL_TRUNCATED]...\n"
                else:
                    content = content[:remain]
        out["content"] = content
        used_total_chars += len(content)
        compacted.append(out)

    return compacted, {
        "enabled": True,
        "original_steps": original_steps,
        "used_steps": len(compacted),
        "original_total_chars": original_total_chars,
        "used_total_chars": used_total_chars,
    }


def _candidate_loop_priority(loop_issue: dict[str, Any]) -> int:
    if not isinstance(loop_issue, dict):
        return 0
    if not _safe_bool(loop_issue.get("is_in_loop")):
        return 0
    role = str(loop_issue.get("loop_role", "") or "").strip().lower()
    if role == "entry":
        return 3
    if role == "exit":
        return 2
    if role == "internal":
        return 1
    return 1


def _candidate_step_sort_key(step_obj: dict[str, Any]) -> tuple[Any, ...]:
    if not isinstance(step_obj, dict):
        return (0, 0, 0.0, 0, 0.0, 0.0, 10**9)
    sid = normalize_step(step_obj.get("step_id"))
    if sid is None:
        sid = 10**9
    irrecoverability_issue = step_obj.get("irrecoverability_issue", {})
    impact = step_obj.get("impact", {})
    data_issue = step_obj.get("data_issue", {})
    if not isinstance(irrecoverability_issue, dict):
        irrecoverability_issue = {}
    if not isinstance(impact, dict):
        impact = {}
    if not isinstance(data_issue, dict):
        data_issue = {}
    confidence = _safe_float(step_obj.get("confidence"), 0.0)
    is_irrecoverable = 1 if _safe_bool(irrecoverability_issue.get("is_irrecoverable")) else 0
    loop_priority = _candidate_loop_priority(step_obj.get("loop_issue", {}))
    impact_score = _safe_float(impact.get("impact_score"), 0.0)
    affected_steps = impact.get("affected_steps")
    affected_cnt = len(affected_steps) if isinstance(affected_steps, list) else 0
    has_data_issue = 1 if _safe_bool(data_issue.get("has_issue")) else 0
    consistency = _safe_float(data_issue.get("consistency_score"), 1.0)
    data_inconsistency = 1.0 - max(0.0, min(1.0, consistency))
    return (
        -is_irrecoverable,
        -loop_priority,
        -impact_score,
        -affected_cnt,
        -has_data_issue,
        -data_inconsistency,
        -confidence,
        sid,
    )


def _rank_candidate_error_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(steps, list):
        return []
    best_by_sid: dict[int, dict[str, Any]] = {}
    for item in steps:
        if not isinstance(item, dict):
            continue
        sid = normalize_step(item.get("step_id"))
        if sid is None:
            continue
        normalized = dict(item)
        normalized["step_id"] = sid
        prev = best_by_sid.get(sid)
        if prev is None or _candidate_step_sort_key(normalized) < _candidate_step_sort_key(prev):
            best_by_sid[sid] = normalized
    ranked = list(best_by_sid.values())
    ranked.sort(key=_candidate_step_sort_key)
    return ranked


def _read_env_chain(*names: str) -> str | None:
    for name in names:
        raw = os.getenv(name)
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    return None


def build_client(*, api_key: str | None = None, base_url: str | None = None) -> OpenAI:
    api_key = api_key or _read_env_chain("CHIEF_API_KEY", "OPENAI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError("Missing CHIEF_API_KEY / OPENAI_API_KEY")

    def _read_float_env(name: str, default: float) -> float:
        raw = os.getenv(name)
        if raw is None or not str(raw).strip():
            return default
        try:
            return float(raw)
        except Exception:
            return default

    def _read_int_env(name: str, default: int) -> int:
        raw = os.getenv(name)
        if raw is None or not str(raw).strip():
            return default
        try:
            return int(raw)
        except Exception:
            return default

    client_timeout_sec = _read_float_env("CHIEF_OPENAI_CLIENT_TIMEOUT_SEC", 180.0)
    client_max_retries = max(0, _read_int_env("CHIEF_OPENAI_MAX_RETRIES", 2))
    client_kwargs: dict[str, Any] = {
        "api_key": api_key.strip(),
        "max_retries": client_max_retries,
    }
    if client_timeout_sec > 0:
        client_kwargs["timeout"] = client_timeout_sec
    base_url = base_url or _read_env_chain("CHIEF_BASE_URL", "OPENAI_API_BASE", "OPENAI_BASE_URL")
    if base_url and base_url.strip():
        client_kwargs["base_url"] = base_url.strip()
    return OpenAI(**client_kwargs)


def configure_runtime(model: str | None = None) -> None:
    global MODEL_NAME, STEP6_MODEL_NAME, client, step6_client
    chosen = model or os.getenv("CHIEF_MODEL") or os.getenv("OPENAI_MODEL") or os.getenv("MODEL_NAME")
    if not chosen or not str(chosen).strip():
        raise RuntimeError("Missing CHIEF_MODEL / OPENAI_MODEL / MODEL_NAME")
    MODEL_NAME = str(chosen).strip()
    client = build_client()
    STEP6_MODEL_NAME = (
        _read_env_chain("CHIEF_STEP6_MODEL", "CHIEF_ORACLE_MODEL")
        or MODEL_NAME
    )
    step6_client = build_client(
        api_key=_read_env_chain("CHIEF_STEP6_API_KEY", "CHIEF_ORACLE_API_KEY", "CHIEF_API_KEY", "OPENAI_API_KEY"),
        base_url=_read_env_chain(
            "CHIEF_STEP6_BASE_URL",
            "CHIEF_ORACLE_BASE_URL",
            "CHIEF_BASE_URL",
            "OPENAI_API_BASE",
            "OPENAI_BASE_URL",
        ),
    )


def _ensure_runtime(model: str | None = None) -> None:
    if client is None or MODEL_NAME is None or (model and str(model).strip() != MODEL_NAME):
        configure_runtime(model=model)


def call_llm(
    *,
    llm_client: OpenAI,
    model: str,
    prompt: str,
    temperature: float = 0.0,
) -> str:
    max_attempts = int(os.getenv("CHIEF_LLM_MAX_ATTEMPTS", "6"))
    retry_base_sec = float(os.getenv("CHIEF_LLM_RETRY_BASE_SEC", "2.0"))
    request_timeout_raw = os.getenv("CHIEF_LLM_REQUEST_TIMEOUT_SEC") or os.getenv("CHIEF_OPENAI_CLIENT_TIMEOUT_SEC")
    request_timeout_sec = None
    if request_timeout_raw and str(request_timeout_raw).strip():
        try:
            request_timeout_sec = float(request_timeout_raw)
        except Exception:
            request_timeout_sec = None

    def _is_retryable(exc: Exception) -> bool:
        s = str(exc).lower()
        retry_markers = [
            "502",
            "bad gateway",
            "gateway",
            "timeout",
            "timed out",
            "connection",
            "service unavailable",
            "temporarily unavailable",
            "rate limit",
        ]
        return any(m in s for m in retry_markers)

    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            request_kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a helpful assistant skilled in analyzing multi-agent conversations.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
            }
            if request_timeout_sec is not None and request_timeout_sec > 0:
                request_kwargs["timeout"] = request_timeout_sec
            resp = llm_client.chat.completions.create(**request_kwargs)
            return resp.choices[0].message.content or ""
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not _is_retryable(exc):
                raise
            delay = retry_base_sec * (2 ** (attempt - 1))
            jitter = random.uniform(0, min(1.0, delay * 0.25))
            time.sleep(delay + jitter)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("LLM call failed without exception detail.")


def call_llm_json(
    *,
    llm_client: OpenAI,
    model: str,
    prompt: str,
    temperature: float = 0.0,
) -> dict[str, Any]:
    max_attempts = int(os.getenv("CHIEF_LLM_MAX_ATTEMPTS", "6"))
    retry_base_sec = float(os.getenv("CHIEF_LLM_RETRY_BASE_SEC", "2.0"))
    request_timeout_raw = os.getenv("CHIEF_LLM_REQUEST_TIMEOUT_SEC") or os.getenv("CHIEF_OPENAI_CLIENT_TIMEOUT_SEC")
    request_timeout_sec = None
    if request_timeout_raw and str(request_timeout_raw).strip():
        try:
            request_timeout_sec = float(request_timeout_raw)
        except Exception:
            request_timeout_sec = None

    def _extract_json_object_text(text: str) -> str:
        raw = (text or "").strip()
        if not raw:
            raise ValueError("Empty JSON response content.")
        fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, flags=re.DOTALL)
        if fence_match:
            return fence_match.group(1).strip()
        start = raw.find("{")
        if start == -1:
            return raw
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(raw)):
            ch = raw[index]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
                continue
            if ch == "{":
                depth += 1
                continue
            if ch == "}":
                depth -= 1
                if depth == 0:
                    return raw[start : index + 1].strip()
        return raw[start:].strip()

    def _sanitize_json_text(text: str) -> str:
        raw = str(text or "")
        if not raw:
            return raw
        out: list[str] = []
        in_string = False
        escape = False
        for ch in raw:
            if in_string:
                if escape:
                    out.append(ch)
                    escape = False
                    continue
                if ch == "\\":
                    out.append(ch)
                    escape = True
                    continue
                if ch == '"':
                    out.append(ch)
                    in_string = False
                    continue
                if ch == "\n":
                    out.append("\\n")
                    continue
                if ch == "\r":
                    out.append("\\r")
                    continue
                if ch == "\t":
                    out.append("\\t")
                    continue
                out.append(ch)
                continue
            if ch == '"':
                in_string = True
            out.append(ch)
        return "".join(out).strip()

    def _parse_json_object_text(text: str) -> tuple[dict[str, Any] | None, str]:
        raw = str(text or "").strip()
        if not raw:
            return None, "empty_json_response"
        candidates: list[str] = []
        seen: set[str] = set()

        def _add(candidate: str | None) -> None:
            if not candidate:
                return
            normalized = candidate.strip()
            if not normalized or normalized in seen:
                return
            seen.add(normalized)
            candidates.append(normalized)

        extracted = _extract_json_object_text(raw)
        _add(raw)
        _add(extracted)
        if extracted and extracted != raw:
            _add(_sanitize_json_text(extracted))
        _add(_sanitize_json_text(raw))

        last_error = "json_parse_failed"
        for candidate in candidates:
            try:
                payload = json.loads(candidate)
            except Exception as exc:
                last_error = str(exc)
                continue
            if isinstance(payload, dict):
                return payload, ""
            last_error = "json_root_not_object"
        return None, last_error

    def _repair_json_object_text(text: str) -> tuple[dict[str, Any] | None, str]:
        repair_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You repair malformed JSON outputs. Return one strict JSON object only. "
                        "Preserve existing fields and semantics. If something is missing or unreadable, "
                        "use null, [], or {} instead of inventing facts."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Convert the following malformed JSON-like text into one strict JSON object only:\n\n{text}",
                },
            ],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        if request_timeout_sec is not None and request_timeout_sec > 0:
            repair_kwargs["timeout"] = request_timeout_sec
        response = llm_client.chat.completions.create(**repair_kwargs)
        repaired_text = response.choices[0].message.content or ""
        payload, parse_error = _parse_json_object_text(repaired_text)
        if isinstance(payload, dict):
            payload["_repair_usage"] = _usage_from_response(response, model)
        return payload, parse_error

    def _is_retryable(exc: Exception) -> bool:
        s = str(exc).lower()
        retry_markers = [
            "502",
            "bad gateway",
            "gateway",
            "timeout",
            "timed out",
            "connection",
            "service unavailable",
            "temporarily unavailable",
            "rate limit",
            "empty json response",
            "json response root must be an object",
            "expecting value",
        ]
        return any(m in s for m in retry_markers)

    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            request_kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a helpful assistant skilled in analyzing multi-agent conversations. Return strict JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "response_format": {"type": "json_object"},
            }
            if request_timeout_sec is not None and request_timeout_sec > 0:
                request_kwargs["timeout"] = request_timeout_sec
            resp = llm_client.chat.completions.create(**request_kwargs)
            content = resp.choices[0].message.content or ""
            usage_summary = _usage_from_response(resp, model)
            payload, parse_error = _parse_json_object_text(content)
            if payload is None:
                payload, repair_error = _repair_json_object_text(content)
                parse_error = repair_error or parse_error
            if not isinstance(payload, dict):
                raise ValueError(parse_error or "JSON response root must be an object.")
            repair_usage = payload.pop("_repair_usage", None) if isinstance(payload, dict) else None
            if isinstance(repair_usage, dict):
                usage_summary = _merge_usage_blocks(usage_summary, repair_usage)
            return {"text": content, "parsed": payload, "usage": usage_summary, "model": model}
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not _is_retryable(exc):
                raise
            delay = retry_base_sec * (2 ** (attempt - 1))
            jitter = random.uniform(0, min(1.0, delay * 0.25))
            time.sleep(delay + jitter)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("LLM JSON call failed without exception detail.")


def call_model(prompt: str) -> str:
    _ensure_runtime()
    assert client is not None and MODEL_NAME is not None
    return call_llm(llm_client=client, model=MODEL_NAME, prompt=prompt, temperature=0.0)


def call_model_json(prompt: str) -> dict[str, Any]:
    _ensure_runtime()
    assert client is not None and MODEL_NAME is not None
    return call_llm_json(llm_client=client, model=MODEL_NAME, prompt=prompt, temperature=0.0)


def call_step6_model(prompt: str) -> str:
    _ensure_runtime()
    assert step6_client is not None and STEP6_MODEL_NAME is not None
    return call_llm(llm_client=step6_client, model=STEP6_MODEL_NAME, prompt=prompt, temperature=0.0)


def call_step6_model_json(prompt: str) -> dict[str, Any]:
    _ensure_runtime()
    assert step6_client is not None and STEP6_MODEL_NAME is not None
    return call_llm_json(llm_client=step6_client, model=STEP6_MODEL_NAME, prompt=prompt, temperature=0.0)


def load_chief_history_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    history = payload.get("history")
    if not isinstance(history, list):
        history = []
    return {
        "history": history,
        "question": str(payload.get("question") or "").strip(),
        "ground_truth": str(payload.get("ground_truth") or "").strip(),
        "source_path": str(path),
        "instance_id": payload.get("instance_id"),
        "repo": payload.get("repo"),
        "base_commit": payload.get("base_commit"),
        "found_files": payload.get("found_files") or [],
        "found_modules": payload.get("found_modules") or [],
        "found_entities": payload.get("found_entities") or [],
    }


def _extract_message_index(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None
    

def _history_step_to_message_map(history_rows: list[dict[str, Any]]) -> dict[int, int | None]:
    mapping: dict[int, int | None] = {}
    if not isinstance(history_rows, list):
        return mapping
    for index, row in enumerate(history_rows):
        if not isinstance(row, dict):
            continue
        sid = normalize_step(row.get("step"))
        if sid is None:
            sid = index
        mapping[sid] = _extract_message_index(row.get("message"))
    return mapping


def step1_generate_subtasks(history_text, question, ground_truth):
    _ = ground_truth
    prompt = (
        "You are an AI assistant tasked with analyzing a multi-step LocAgent trajectory for a code localization benchmark.\n"
        f"The problem is: {question}\n"
        "Scenario context: this trace is converted from LocAgent record logs and is used for replay-oriented failure analysis.\n"
        "Diagnose the trajectory only from the execution trace and task description.\n\n"
        "Here is the trajectory in JSON format:\n"
        + str(history_text)
        + f"\n\nThere are total {len(history_text)} steps.\n"
        "Each entry schema is:\n"
        "- step: step index string like 'step12'\n"
        "- role: source/agent name\n"
        "- content: combined text with [INPUT] and [OUTPUT]\n\n"
        "Based on this trajectory, please decompose the reasoning into semantic subtasks.\n"
        "You must perform a self-reflection process to optimize your decomposition:\n"
        "1. Draft Optimization: propose an initial set of subtasks.\n"
        "2. Evidence Alignment: ensure each subtask’s step range aligns with the trajectory.\n"
        "3. Final Optimization: ensure step ranges are continuous, cover all steps, and do NOT overlap.\n\n"
        "Return strict JSON only with this schema:\n"
        "{\n"
        '  "subtasks": [\n'
        "    {\n"
        '      "name": "subtask name",\n'
        '      "start_step": 0,\n'
        '      "end_step": 2,\n'
        '      "oracle": "what should happen in this subtask",\n'
        '      "evidence": "one-line key supporting evidence",\n'
        '      "loop_info": {\n'
        '        "is_loop_related": false,\n'
        '        "loop_role": "entry/internal/exit/none",\n'
        '        "loop_group_id": null,\n'
        '        "reversibility": "reversible/partial/irreversible",\n'
        '        "loop_risk_score": 0.0\n'
        "      }\n"
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Loop detection rule: If steps show repeated searching around the same wrong anchor, repeated retrievals, or cyclic re-evaluation of the same bad hypothesis, mark them as loop-related.\n\n"
        "Important:\n"
        "- Use only the fields in the schema.\n"
        "- Step ranges must be contiguous, cover all steps, and must NOT overlap.\n"
        "- JSON root must be an object.\n"
    )
    response = call_model_json(prompt)
    result_text = str(response.get("text") or "").strip()
    payload = response.get("parsed") if isinstance(response.get("parsed"), dict) else {}
    raw_subtasks = payload.get("subtasks")
    if not isinstance(raw_subtasks, list):
        raw_subtasks = []
    subtasks = []
    for index, item in enumerate(raw_subtasks):
        if not isinstance(item, dict):
            continue
        try:
            start_step = int(item.get("start_step"))
            end_step = int(item.get("end_step"))
        except Exception:
            continue
        loop_info_raw = item.get("loop_info")
        if not isinstance(loop_info_raw, dict):
            loop_info_raw = {}
        loop_group_id = loop_info_raw.get("loop_group_id")
        if isinstance(loop_group_id, str) and loop_group_id.strip().lower() == "null":
            loop_group_id = None
        subtasks.append(
            {
                "id": f"S{index + 1}",
                "name": str(item.get("name") or "").strip(),
                "step_range": f"{start_step}-{end_step}",
                "oracle": str(item.get("oracle") or "").strip(),
                "evidence": str(item.get("evidence") or "").strip(),
                "loop_info": {
                    "is_loop_related": bool(loop_info_raw.get("is_loop_related")),
                    "loop_role": str(loop_info_raw.get("loop_role") or "none").strip() or "none",
                    "loop_group_id": loop_group_id,
                    "reversibility": str(loop_info_raw.get("reversibility") or "reversible").strip() or "reversible",
                    "loop_risk_score": float(loop_info_raw.get("loop_risk_score") or 0.0),
                },
            }
        )
    return subtasks, result_text, response.get("usage") or _empty_usage()


def step2_generate_subtasks_edges(history_text, question, ground_truth, subtasks):
    _ = ground_truth
    prompt = (
        "You are an expert in causal reasoning and trajectory analysis for code localization.\n"
        f"The problem is: {question}\n"
        "Scenario context: this trace is converted from LocAgent record logs and is used for replay-oriented failure analysis.\n"
        "Diagnose dependencies only from the execution trace and task description.\n\n"
        "Here is the trajectory in JSON format:\n"
        + str(history_text)
        + f"\n\nThere are total {len(history_text)} steps.\n"
        "Each entry contains step/role/content where content is [INPUT]+[OUTPUT].\n\n"
        "Here are the subtasks with their IDs (in execution order):\n"
        + str(subtasks)
        + "\n\nNow, construct causal edges ONLY for consecutive subtask pairs: (S1->S2), (S2->S3), ...\n"
        "For each consecutive pair (Si, S(i+1)), you MUST output ONE block in the following exact format:\n\n"
        "From: <upstream subtask id, e.g., S1>\n"
        "To: <downstream subtask id, e.g., S2>\n"
        "Type: data_dependency or logical_prereq\n"
        "Strength: 0.xx\n"
        "Explanation: one-line explanation of why the downstream subtask depends on the upstream subtask.\n"
        "Data_Transfer:\n"
        "{\n"
        "  upstream_output:\n"
        "  - data_item: \"...\"\n"
        "    data_type: \"numeric/text/list/boolean\"\n"
        "    producer_steps: [0, 1, 2]\n"
        "    producer_agents: [\"agent1\", \"agent2\"]\n"
        "  downstream_usage:\n"
        "  - data_item: \"...\"\n"
        "    consumer_steps: [3, 4]\n"
        "    consumer_agents: [\"agentY\"]\n"
        "    usage_type: \"calculation/condition/retrieval/reference\"\n"
        "    correctness: \"correct/misinterpreted/misused\"\n"
        "  consistency_score: 0.xx\n"
        "}\n"
        "Failure Modes:\n"
        "- type: loop_issue/data_issue/irrecoverability_issue\n"
        "  description: ...\n"
        "  severity: 0.xx\n"
        "  if_from_wrong: ...\n"
        "  likely_effect_on_to: ...\n\n"
        "Return strict JSON only with root object:\n"
        "{\n"
        '  "subtasks_edges": [\n'
        "    {\n"
        '      "from": "S1",\n'
        '      "to": "S2",\n'
        '      "type": "data_dependency",\n'
        '      "strength": 0.0,\n'
        '      "explanation": "short explanation",\n'
        '      "data_transfer": {\n'
        '        "upstream_output": [{"data_item": "...", "data_type": "text", "producer_steps": [0], "producer_agents": ["agent"]}],\n'
        '        "downstream_usage": [{"data_item": "...", "consumer_steps": [1], "consumer_agents": ["agent"], "usage_type": "reference", "correctness": "correct"}],\n'
        '        "consistency_score": 0.0\n'
        "      },\n"
        '      "failure_modes": [{"type": "loop_issue", "description": "...", "severity": 0.0, "if_from_wrong": "...", "likely_effect_on_to": "..."}]\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )
    response = call_model_json(prompt)
    raw = str(response.get("text") or "").strip()
    payload = response.get("parsed") if isinstance(response.get("parsed"), dict) else {}
    edges = payload.get("subtasks_edges")
    if not isinstance(edges, list):
        edges = []
    normalized_edges = []
    for item in edges:
        if not isinstance(item, dict):
            continue
        data_transfer = item.get("data_transfer")
        if not isinstance(data_transfer, dict):
            data_transfer = {}
        failure_modes = item.get("failure_modes")
        if not isinstance(failure_modes, list):
            failure_modes = []
        normalized_edges.append(
            {
                "from": str(item.get("from") or "").strip(),
                "to": str(item.get("to") or "").strip(),
                "type": str(item.get("type") or "").strip(),
                "strength": float(item.get("strength") or 0.0),
                "explanation": str(item.get("explanation") or "").strip(),
                "failure_modes": [fm for fm in failure_modes if isinstance(fm, dict)],
                "data_transfer": {
                    "upstream_output": [x for x in (data_transfer.get("upstream_output") or []) if isinstance(x, dict)],
                    "downstream_usage": [x for x in (data_transfer.get("downstream_usage") or []) if isinstance(x, dict)],
                    "consistency_score": float(data_transfer.get("consistency_score") or 0.0),
                },
            }
        )
    return {"subtasks_edges": normalized_edges}, raw, response.get("usage") or _empty_usage()


def step3_generate_agents(history_text, question, ground_truth, subtasks):
    subtask_lines = [
        f"- id: {s.get('id')}, name: {s.get('name')}, step_range: {s.get('step_range')}"
        for s in subtasks
    ]
    _ = ground_truth
    prompt = (
        "You are an AI assistant tasked with analyzing LocAgent execution traces.\n"
        f"The problem is: {question}\n"
        "Scenario context: this trace is converted from LocAgent record logs and is used for replay-oriented failure analysis.\n"
        "Diagnose agent behavior only from the execution trace and task description.\n\n"
        "Here is the trajectory in JSON format:\n"
        + str(history_text)
        + f"\n\nThere are total {len(history_text)} steps.\n"
        "Each entry contains step/role/content where role is the source and content is [INPUT]+[OUTPUT].\n\n"
        "Below are the subtasks :\n"
        + "\n".join(subtask_lines)
        + "\n\nYour job:\n"
        "1. For each subtask, identify the agents that actively perform actions within its step_range.\n"
        "2. Summarize each agent's behavior into Action / Observation / Thought / Result.\n"
        "3. Within each subtask, identify step-level data flows: which step produces a data_item and which later step(s) consume it.\n\n"
        "Return strict JSON only with this schema:\n"
        "{\n"
        '  "subtasks": [\n'
        "    {\n"
        '      "name": "subtask name",\n'
        '      "agents": [{"agent": "name", "action": "...", "observation": "...", "thought": "...", "result": "..."}],\n'
        '      "data_flow": [{"from_step": 0, "to_step": 1, "source_agent": "a", "target_agent": "b", "data_item": "...", "data_type": "text", "transformation": "...", "correctness": "correct", "confidence": 0.0}]\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )
    response = call_model_json(prompt)
    result_text = str(response.get("text") or "").strip()
    payload = response.get("parsed") if isinstance(response.get("parsed"), dict) else {}
    subtasks_payload = payload.get("subtasks")
    if not isinstance(subtasks_payload, list):
        subtasks_payload = []
    parsed_by_name = {
        str(item.get("name") or "").strip(): {
            "agents": [agent for agent in (item.get("agents") or []) if isinstance(agent, dict)],
            "data_flow": [flow for flow in (item.get("data_flow") or []) if isinstance(flow, dict)],
        }
        for item in subtasks_payload
        if isinstance(item, dict)
    }
    subtasks_agents = []
    for subtask in subtasks:
        name = subtask.get("name") or subtask.get("Subtask Name")
        parsed = parsed_by_name.get(name, {"agents": [], "data_flow": []})
        subtasks_agents.append(
            {
                "id": subtask.get("id"),
                "name": name,
                "step_range": subtask.get("step_range"),
                "oracle": subtask.get("oracle"),
                "evidence": subtask.get("evidence"),
                "loop_info": subtask.get("loop_info"),
                "agents": parsed["agents"],
                "data_flow": parsed["data_flow"],
            }
        )
    return subtasks_agents, result_text, response.get("usage") or _empty_usage()


def step4_generate_agents_edges(history_text, question, ground_truth, subtasks_agents):
    subtask_agent_lines = []
    for subtask in subtasks_agents:
        agent_names = [a.get("agent") or a.get("Agent") or "" for a in subtask.get("agents", [])]
        agent_names = [a for a in agent_names if a]
        subtask_agent_lines.append(
            f"- id: {subtask.get('id')}, name: {subtask.get('name')}, step_range: {subtask.get('step_range')}, agents: {agent_names}"
        )
    _ = ground_truth
    prompt = (
        "You are an expert in causal reasoning and trajectory analysis for code localization.\n"
        f"The problem is: {question}\n"
        "Scenario context: this trace is converted from LocAgent record logs and is used for replay-oriented failure analysis.\n"
        "Diagnose failure propagation only from the execution trace and task description.\n\n"
        "Here is the trajectory in JSON format:\n"
        + str(history_text)
        + f"\n\nThere are total {len(history_text)} steps.\n"
        "Each entry contains step/role/content where role is the source and content is [INPUT]+[OUTPUT].\n\n"
        "Below are the subtasks with their agents:\n"
        + "\n".join(subtask_agent_lines)
        + "\n\nYour job:\n"
        "- For each subtask, construct causal edges BETWEEN agents inside this subtask only.\n"
        "- Do NOT create edges across different subtasks.\n"
        "- Use the agent-level DAG to describe how observations, reasoning, and decisions flow from one agent to another.\n\n"
        "Return strict JSON only with this schema:\n"
        "{\n"
        '  "subtasks": [\n'
        "    {\n"
        '      "name": "subtask name",\n'
        '      "agents_edges": [{"From_agent": "a", "To_agent": "b", "agent_dependency_type": "obs_dependency", "agent_strength": 0.0, "agent_explanation": "...", "agent_failure_modes": [{"type": "loop_issue", "description": "...", "severity": 0.0, "if_from_agent_wrong": "...", "likely_effect_on_to_agent": "..."}]}]\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )
    response = call_model_json(prompt)
    result_text = str(response.get("text") or "").strip()
    payload = response.get("parsed") if isinstance(response.get("parsed"), dict) else {}
    subtasks_payload = payload.get("subtasks")
    if not isinstance(subtasks_payload, list):
        subtasks_payload = []
    all_subtask_edges = []
    for item in subtasks_payload:
        if not isinstance(item, dict):
            continue
        all_subtask_edges.append(
            {
                "The Subtask Name": str(item.get("name") or "").strip(),
                "Agents_edges": [edge for edge in (item.get("agents_edges") or []) if isinstance(edge, dict)],
            }
        )
    return all_subtask_edges, result_text, response.get("usage") or _empty_usage()


def step5_predict_candidate_set(history_text, question, ground_truth, dag_graph):
    step_to_message = _history_step_to_message_map(history_text if isinstance(history_text, list) else [])
    _ = ground_truth
    prompt = f"""You are an AI assistant analyzing a LocAgent code localization trajectory.

Problem:
{question}

Trajectory:
{history_text}

There are {len(history_text)} steps in total.
Each step contains:
- step: step id
- role: message source
- content: the message content published by the agent at that step

Reasoning graph:
{dag_graph}

Your task is not to assign failure to one uniquely earliest critical step. Your task is to identify a set of candidate steps that are suitable for oracle replacement experiments.

In other words, identify the LocAgent decision steps whose message content, if replaced with an ideal oracle message, is most likely to change the downstream trajectory, repair the failure path, or validate the localization.

Focus on these four candidate types:

1. branch_control
- Steps that choose which repo region, file family, module, entity, retrieval path, or ranking route to pursue next.
- Steps that commit to a search direction, stop searching too early, or decide which candidate evidence to trust.

2. wrong_information
- Steps that misuse, misinterpret, fabricate, or prematurely solidify information as fact.
- Pay special attention to wrong file/module/entity hypotheses or wrong readings of tool outputs that later contaminate downstream reasoning.

3. bad_loop_entry
- Steps that push the system into repeated low-value exploration around the same wrong anchor, repeated retrieval over the same bad clue, or repeated graph/BM25 traversal without changing the search basis.
- Prefer the entry step that caused the loop, not every step inside the loop.

4. recovery_suppression
- Steps where a recovery opportunity, alternate code region, or corrective signal already exists, but the step ignores it, suppresses it, or prematurely finalizes a worse candidate instead.

Analysis requirements:
1. Understand the trajectory globally.
- Understand the search flow, candidate evolution, tool usage, and failure propagation path.

2. Use the reasoning graph.
- Use subtask.loop_info and agent_edges to identify loop structure (entry / internal / exit).
- Use data_transfer and step-level data flow, if available, to trace how key localization evidence is produced, propagated, misused, or contaminated.
- Do not focus only on the final localization output. Prefer steps whose replacement is likely to change downstream behavior.

3. Optimize for intervention value, not unique blame.
- The goal is not to find a unique root cause.
- A step may belong to multiple candidate types.
- The candidate set should cover different high-value intervention positions, such as upstream routing decisions, midstream evidence contamination points, loop entry points, and recovery-suppression points.

4. Judge the following for each candidate:
- Does this step control downstream branching?
- Does this step first solidify wrong information that later gets reused?
- Does this step cause entry into a bad loop?
- Does this step suppress an available recovery path?
- If the message content at this step were replaced, would the downstream trajectory likely change?

5. Exclude low-value candidates unless they clearly change downstream behavior:
- pure final formatting steps
- pure tool-output steps
- pure observation or echo steps
- pure late-stage symptom steps

Now strictly follow this format:

Candidate Error Subtasks: [Id1, Id2, ...]
Candidate Error Agents: [agent1, agent2, ...]

Candidate Error Steps:
- step_id: <integer step id in the conversation>
  agent_in_step: [agent1, agent2, ...]
  candidate_type: [branch_control, wrong_information, bad_loop_entry, recovery_suppression]
  loop_issue:
    is_in_loop: true/false
    loop_role: entry/internal/exit/none
    loop_group_id: L1/L2/... or null
  data_issue:
    has_issue: true/false
    data_item: "short description of the key data item; use 'none' if no data issue"
    source_step: <integer step id or null>
    consistency_score: 0.xx
    explanation: brief explanation of whether the evidence or hypothesis is fabricated, misinterpreted, misused, or has no major issue.
  irrecoverability_issue:
    is_irrecoverable: true/false
    reason: brief explanation of whether this step makes the correct localization path hard to recover; if it only suppresses recovery without fully blocking it, say that here.
  impact:
    affected_steps: [step_id_1, step_id_2, ...]
    impact_score: 0.xx
  information:
    input: <key upstream information or context received by this step>
    output: <key published hypothesis, routing decision, instruction, or conclusion from this step>
  confidence: 0.xx
...

Output requirements:
- Output at least 8 candidate error steps; 8-10 is preferred.
- confidence is the static intervention score for this candidate in the original trajectory. Use it to estimate how promising this step is as an oracle-replacement target before any replay. Higher confidence means replacing this step is more likely to change downstream behavior, repair the failure path, or validate the localization.
- A step may belong to multiple candidate types.
- Candidate Error Steps do not need to be ranked by unique blame.
- Prioritize intervention coverage and trajectory-edit value.
- If multiple steps are plausibly useful, keep them.
- Ensure each major failure propagation chain contributes at least one early branch-control candidate whenever such a step exists.
- If a step is only inside a loop but the real issue is the loop entry, prefer the entry step.
- If a step is only a late visible symptom but an earlier routing decision, evidence commitment, or suppression of a better candidate would change the trajectory, prefer the earlier high-leverage step.
- Do not use special symbols, do not add extra commentary, and do not output fields beyond the schema above.
- Return strict JSON only with root object:
{{
  "candidate_error_subtasks": ["S1", "S2"],
  "candidate_error_agents": ["LocAgent"],
  "candidate_error_steps": [
    {{
      "step_id": 12,
      "agent_in_step": ["LocAgent"],
      "candidate_type": ["branch_control"],
      "loop_issue": {{"is_in_loop": false, "loop_role": "none", "loop_group_id": null}},
      "data_issue": {{"has_issue": false, "data_item": "none", "source_step": null, "consistency_score": 1.0, "explanation": "none"}},
      "irrecoverability_issue": {{"is_irrecoverable": false, "reason": "none"}},
      "impact": {{"affected_steps": [13, 14], "impact_score": 0.8}},
      "information": {{"input": "...", "output": "..."}},
      "confidence": 0.8
    }}
  ]
}}
"""
    response = call_model_json(prompt)
    result_text = str(response.get("text") or "").strip()
    payload = response.get("parsed") if isinstance(response.get("parsed"), dict) else {}
    candidate_error_subtasks = [str(x).strip() for x in (payload.get("candidate_error_subtasks") or []) if str(x).strip()]
    candidate_error_agents = [str(x).strip() for x in (payload.get("candidate_error_agents") or []) if str(x).strip()]
    candidate_error_steps = []
    for item in payload.get("candidate_error_steps") or []:
        if not isinstance(item, dict):
            continue
        try:
            step_id = int(item.get("step_id"))
        except Exception:
            continue
        message_idx = step_to_message.get(step_id)
        if not isinstance(message_idx, int):
            continue
        candidate_error_steps.append(
            {
                "step_id": step_id,
                "message": message_idx,
                "agent_in_step": [str(x).strip() for x in (item.get("agent_in_step") or []) if str(x).strip()],
                "candidate_type": [str(x).strip() for x in (item.get("candidate_type") or []) if str(x).strip()],
                "loop_issue": item.get("loop_issue") if isinstance(item.get("loop_issue"), dict) else {},
                "data_issue": item.get("data_issue") if isinstance(item.get("data_issue"), dict) else {},
                "irrecoverability_issue": item.get("irrecoverability_issue") if isinstance(item.get("irrecoverability_issue"), dict) else {},
                "impact": item.get("impact") if isinstance(item.get("impact"), dict) else {},
                "information": item.get("information") if isinstance(item.get("information"), dict) else {},
                "confidence": float(item.get("confidence") or 0.0),
            }
        )
    candidate_error_steps = _rank_candidate_error_steps(candidate_error_steps)[:10]
    return {
        "candidate_error_subtasks": candidate_error_subtasks,
        "candidate_error_agents": candidate_error_agents,
        "candidate_error_steps": candidate_error_steps,
    }, result_text, response.get("usage") or _empty_usage()


def _step6_to_int(value):
    try:
        return int(value)
    except Exception:
        return None


def _step6_to_float(value):
    try:
        return float(value)
    except Exception:
        return None


def _step6_split_combined_io_text(content_text: str) -> tuple[str, str]:
    text = str(content_text or "")
    match = re.search(r"(?is)\[INPUT\]\s*(.*?)\s*\[OUTPUT\]\s*(.*)\Z", text)
    if not match:
        return text, ""
    return match.group(1).strip(), match.group(2).strip()


def _step6_localize_candidates(history_text, candidate_set, raw_history_text=None):
    candidate_steps = candidate_set.get("candidate_error_steps", [])
    if not isinstance(candidate_steps, list):
        candidate_steps = []
    source_history = raw_history_text if isinstance(raw_history_text, list) else history_text
    history_by_step: dict[int, dict[str, Any]] = {}
    if isinstance(source_history, list):
        for index, item in enumerate(source_history):
            if not isinstance(item, dict):
                continue
            sid = normalize_step(item.get("step"))
            if sid is None:
                sid = index
            history_by_step[sid] = {
                "step_id": sid,
                "message": _extract_message_index(item.get("message")),
                "role": str(item.get("role", "")).strip(),
                "content": str(item.get("content", "")),
            }
    localized_candidates = []
    for item in candidate_steps:
        if not isinstance(item, dict):
            continue
        sid = normalize_step(item.get("step_id"))
        if sid is None:
            continue
        local_ctx = []
        for wid in range(max(0, sid - 2), sid + 1):
            entry = history_by_step.get(wid)
            if entry:
                local_ctx.append(entry)
        target_entry = history_by_step.get(sid, {})
        prev_entry = history_by_step.get(sid - 1, {})
        target_content = str(target_entry.get("content", ""))
        prev_content = str(prev_entry.get("content", ""))
        target_input, target_output = _step6_split_combined_io_text(target_content)
        prev_input, prev_output = _step6_split_combined_io_text(prev_content)
        original_input_text = target_output if target_output else (target_input if target_input else target_content)
        original_direction_text = prev_output if prev_output else (prev_input if prev_input else prev_content)
        localized_candidates.append(
            {
                "step_id": sid,
                "message": target_entry.get("message"),
                "agent_in_step": item.get("agent_in_step", []),
                "candidate_type": item.get("candidate_type", []),
                "loop_issue": item.get("loop_issue", {}),
                "data_issue": item.get("data_issue", {}),
                "irrecoverability_issue": item.get("irrecoverability_issue", {}),
                "impact": item.get("impact", {}),
                "information": item.get("information", {}),
                "confidence": item.get("confidence"),
                "original_direction_text": original_direction_text,
                "original_input_text": original_input_text,
                "context_window": local_ctx,
            }
        )
    return localized_candidates, source_history


def _step6_render_full_history(history_rows):
    if not isinstance(history_rows, list) or not history_rows:
        return "(no trajectory available)"
    blocks = []
    for index, row in enumerate(history_rows[:200]):
        if not isinstance(row, dict):
            continue
        sid = normalize_step(row.get("step"))
        if sid is None:
            sid = index
        role = str(row.get("role", "")).strip() or "unknown"
        content = _compact_text_block(str(row.get("content", "")), 900)
        blocks.append(f"[Step {sid}] role={role}\n{content}")
    return "\n\n".join(blocks) if blocks else "(no trajectory available)"


def _step6_render_candidate_block(candidate, *, use_type_guidance=True):
    if not isinstance(candidate, dict):
        return "(no candidate block available)"
    ctx_rows = []
    for row in candidate.get("context_window", []):
        if not isinstance(row, dict):
            continue
        row_step = row.get("step_id")
        row_role = str(row.get("role", "")).strip() or "unknown"
        row_content = _compact_text_block(str(row.get("content", "")), 500)
        ctx_rows.append(f"  - step {row_step} | role={row_role} | content={json.dumps(row_content, ensure_ascii=False)}")
    if not ctx_rows:
        ctx_rows = ["  - (no local context rows)"]
    return "\n".join(
        [
            "[Candidate 1]",
            f"step_id: {candidate.get('step_id')}",
            f"message: {candidate.get('message')}",
            f"agent_in_step: {json.dumps(candidate.get('agent_in_step', []), ensure_ascii=False)}",
            f"candidate_type: {json.dumps(candidate.get('candidate_type', []) if use_type_guidance else [], ensure_ascii=False)}",
            f"loop_issue: {json.dumps(candidate.get('loop_issue', {}), ensure_ascii=False)}",
            f"data_issue: {json.dumps(candidate.get('data_issue', {}), ensure_ascii=False)}",
            f"irrecoverability_issue: {json.dumps(candidate.get('irrecoverability_issue', {}), ensure_ascii=False)}",
            f"impact: {json.dumps(candidate.get('impact', {}), ensure_ascii=False)}",
            f"information: {json.dumps(candidate.get('information', {}), ensure_ascii=False)}",
            f"confidence: {candidate.get('confidence')}",
            f"original_direction_text: {json.dumps(str(candidate.get('original_direction_text', '')), ensure_ascii=False)}",
            f"original_input_text: {json.dumps(str(candidate.get('original_input_text', '')), ensure_ascii=False)}",
            "context_window:",
            *ctx_rows,
        ]
    )


def _step6_primary_candidate_type(candidate):
    if not isinstance(candidate, dict):
        return "branch_control"
    raw_types = candidate.get("candidate_type", [])
    candidate_types = [str(item).strip() for item in raw_types if str(item).strip()] if isinstance(raw_types, list) else []
    priority = ["bad_loop_entry", "recovery_suppression", "wrong_information", "branch_control"]
    for item in priority:
        if item in candidate_types:
            return item
    return candidate_types[0] if candidate_types else "branch_control"


def _step6_render_failure_memory_block(failure_memory):
    if not isinstance(failure_memory, dict) or not failure_memory:
        return "(no prior failure memory available)"
    return json.dumps(failure_memory, ensure_ascii=False, indent=2)


def _failure_memory_avoid_keys(failure_memory):
    avoided_steps: set[int] = set()
    avoided_messages: set[int] = set()
    if not isinstance(failure_memory, dict):
        return avoided_steps, avoided_messages
    items = failure_memory.get("items")
    if not isinstance(items, list):
        return avoided_steps, avoided_messages
    for item in items:
        if not isinstance(item, dict):
            continue
        if _safe_bool(item.get("replay_success")):
            continue
        sid = normalize_step(item.get("selected_primary_step"))
        if sid is not None:
            avoided_steps.add(sid)
        mid = _extract_message_index(item.get("selected_primary_message"))
        if mid is not None:
            avoided_messages.add(mid)
    return avoided_steps, avoided_messages


def _step6_type_guidance(candidate):
    primary_type = _step6_primary_candidate_type(candidate)
    shared_rules = [
        "- The intervention must be locally faithful to the target step.",
        "- It must change downstream behavior, not just restate the original content.",
        "- It should prefer a concrete next localization action or corrected intermediate localization judgment over abstract replanning.",
        "- It must avoid previously failed answers, paths, files, modules, entities, queries, or tools listed in failure memory.",
    ]
    type_specific = {
        "bad_loop_entry": [
            "- Stop the current failed search loop explicitly.",
            "- Do not send the trajectory back to the same failed anchor, query, or retrieval path.",
            "- Force one concrete alternative code-region or evidence-gathering action immediately.",
        ],
        "recovery_suppression": [
            "- Reopen the recovery path explicitly instead of allowing premature commitment.",
            "- Require the next step to inspect the overlooked evidence or better candidate now.",
            "- Prevent the agent from finalizing localization before the missing verification happens.",
        ],
        "wrong_information": [
            "- Replace the wrong intermediate hypothesis, evidence interpretation, or ranking judgment with a corrected local artifact.",
            "- Require downstream reasoning to use the corrected evidence source or recomputation path.",
            "- Prevent the same contaminated datum from being reused again.",
        ],
        "branch_control": [
            "- Redirect the trajectory onto the correct search branch as early as possible.",
            "- Specify which code region, evidence type, or retrieval route should be used next and which one should not be used.",
            "- Prefer concrete routing decisions over vague strategic advice.",
        ],
    }
    lines = [f"Primary candidate type: {primary_type}"]
    lines.extend(shared_rules)
    lines.extend(type_specific.get(primary_type, []))
    return "\n".join(lines)


def _step6_build_single_candidate_prompt(
    question,
    full_history_block,
    candidate,
    localized_candidates=None,
    failure_memory=None,
    use_type_guidance=True,
):
    context = build_locagent_step6_context(
        question=question,
        target_candidate=candidate if isinstance(candidate, dict) else {},
        localized_candidates=localized_candidates if isinstance(localized_candidates, list) else ([candidate] if isinstance(candidate, dict) else []),
        failure_memory=failure_memory,
        use_type_guidance=bool(use_type_guidance),
    )
    context["full_history_excerpt"] = _compact_text_block(full_history_block, 6000)
    context["legacy_candidate_block"] = _step6_render_candidate_block(candidate, use_type_guidance=bool(use_type_guidance))
    return build_locagent_step6_prompt(context)


def _step6_compose_local_oracle_text(item, fallback_candidate=None):
    item = item if isinstance(item, dict) else {}
    fallback_candidate = fallback_candidate if isinstance(fallback_candidate, dict) else {}
    lines: list[str] = []

    local_mistake = str(item.get("local_mistake") or "").strip()
    ranking_rule = str(item.get("ranking_rule") or "").strip()
    prioritize = [str(x).strip() for x in item.get("prioritize", []) if str(x).strip()] if isinstance(item.get("prioritize"), list) else []
    deprioritize = [str(x).strip() for x in item.get("deprioritize", []) if str(x).strip()] if isinstance(item.get("deprioritize"), list) else []
    required_evidence = [str(x).strip() for x in item.get("required_evidence", []) if str(x).strip()] if isinstance(item.get("required_evidence"), list) else []
    finish_condition = str(item.get("finish_condition") or "").strip()
    objective = str(item.get("objective") or "").strip()
    candidate_type = _step6_primary_candidate_type(fallback_candidate)

    if objective:
        lines.append(objective)
    if local_mistake:
        lines.append(f"Local mistake to correct: {local_mistake}")
    if ranking_rule:
        lines.append(f"Ranking rule: {ranking_rule}")
    if prioritize:
        lines.append("Prioritize:")
        lines.extend(f"- {entry}" for entry in prioritize[:4])
    if deprioritize:
        lines.append("Deprioritize:")
        lines.extend(f"- {entry}" for entry in deprioritize[:4])
    if required_evidence:
        lines.append("Before finishing, confirm:")
        lines.extend(f"- {entry}" for entry in required_evidence[:4])
    if finish_condition:
        lines.append(f"Finish only when: {finish_condition}")
    if not lines:
        lines.append(
            f"Apply a stronger {candidate_type} local oracle here: correct the local ranking or branch decision using only prefix evidence, and avoid generic exploration advice."
        )
    return "\n".join(lines).strip()


def _step6_normalize_plan_item(item, fallback_candidate=None):
    item = item if isinstance(item, dict) else {}
    step_id = _step6_to_int(item.get("step_id"))
    if step_id is None and isinstance(fallback_candidate, dict):
        step_id = _step6_to_int(fallback_candidate.get("step_id"))
    if step_id is None:
        return None
    message_idx = None
    if isinstance(item, dict):
        message_idx = _extract_message_index(item.get("message"))
    if message_idx is None and isinstance(fallback_candidate, dict):
        message_idx = _extract_message_index(fallback_candidate.get("message"))
    agent_in_step = item.get("agent_in_step", [])
    if not isinstance(agent_in_step, list):
        agent_in_step = []
    agent_in_step = [str(x).strip() for x in agent_in_step if str(x).strip()]
    if not agent_in_step and isinstance(fallback_candidate, dict):
        raw_agents = fallback_candidate.get("agent_in_step", [])
        if isinstance(raw_agents, list):
            agent_in_step = [str(x).strip() for x in raw_agents if str(x).strip()]
    objective = str(item.get("objective") or "").strip() or "Provide the locally faithful oracle output for this step."
    local_mistake = str(item.get("local_mistake") or "").strip()
    ranking_rule = str(item.get("ranking_rule") or "").strip()
    prioritize = [str(x).strip() for x in item.get("prioritize", []) if str(x).strip()] if isinstance(item.get("prioritize"), list) else []
    deprioritize = [str(x).strip() for x in item.get("deprioritize", []) if str(x).strip()] if isinstance(item.get("deprioritize"), list) else []
    required_evidence = [str(x).strip() for x in item.get("required_evidence", []) if str(x).strip()] if isinstance(item.get("required_evidence"), list) else []
    finish_condition = str(item.get("finish_condition") or "").strip()
    structured_text = _step6_compose_local_oracle_text(item, fallback_candidate=fallback_candidate)
    has_structured_oracle = any(
        [
            bool(local_mistake),
            bool(ranking_rule),
            bool(prioritize),
            bool(deprioritize),
            bool(required_evidence),
            bool(finish_condition),
        ]
    )
    replace_input_text = (
        structured_text
        if has_structured_oracle
        else (str(item.get("replace_input_text") or "").strip() or structured_text)
    )
    dbg_text = (
        structured_text
        if has_structured_oracle
        else (str(item.get("dbg_edit_as_input_text") or "").strip() or structured_text)
    )
    dbg_json = item.get("dbg_edit_as_input_json", {})
    if not isinstance(dbg_json, dict):
        dbg_json = {}
    json_content = dbg_json.get("content")
    if not isinstance(json_content, str) or not json_content.strip():
        json_content = dbg_text or replace_input_text or structured_text
    json_source = dbg_json.get("source")
    if not isinstance(json_source, str) or not json_source.strip():
        json_source = "user"
    if not replace_input_text:
        replace_input_text = dbg_text or str(json_content or "").strip() or structured_text
    if not replace_input_text and isinstance(fallback_candidate, dict):
        replace_input_text = str(
            fallback_candidate.get("original_input_text")
            or (fallback_candidate.get("information") or {}).get("output")
            or ""
        ).strip()
    if not replace_input_text:
        return None
    expected_effect = str(item.get("expected_effect") or "").strip() or "Shift the trajectory onto a corrected localization branch."
    confidence = _step6_to_float(item.get("confidence"))
    if confidence is None and isinstance(fallback_candidate, dict):
        confidence = _step6_to_float(fallback_candidate.get("confidence"))
    return {
        "step_id": step_id,
        "message": message_idx,
        "agent_in_step": agent_in_step,
        "objective": objective,
        "replace_input_text": replace_input_text,
        "dbg_edit_as_input_text": replace_input_text,
        "dbg_edit_as_input_json": {"content": replace_input_text, "source": str(json_source)},
        "expected_effect": expected_effect,
        "confidence": confidence,
        "local_mistake": local_mistake,
        "ranking_rule": ranking_rule,
        "prioritize": prioritize,
        "deprioritize": deprioritize,
        "required_evidence": required_evidence,
        "finish_condition": finish_condition,
        "planner_source": "loc_local_oracle_v1",
        "planner_model": STEP6_MODEL_NAME,
    }


def step6_generate_plan_for_candidate(
    history_text,
    question,
    ground_truth,
    candidate_set,
    target_step_id,
    raw_history_text=None,
    failure_memory=None,
    use_type_guidance=True,
):
    _ = ground_truth
    localized_candidates, source_history = _step6_localize_candidates(
        history_text,
        candidate_set,
        raw_history_text=raw_history_text,
    )
    sid = normalize_step(target_step_id)
    if sid is None:
        raise ValueError(f"Invalid target candidate step: {target_step_id}")
    target_candidate = None
    for candidate in localized_candidates:
        if isinstance(candidate, dict) and candidate.get("step_id") == sid:
            target_candidate = candidate
            break
    if not isinstance(target_candidate, dict):
        raise KeyError(f"Candidate step {sid} not found in step5 candidate set")
    full_history_block = _step6_render_full_history(source_history)
    response = call_step6_model_json(
        _step6_build_single_candidate_prompt(
            question,
            full_history_block,
            target_candidate,
            localized_candidates=localized_candidates,
            failure_memory=failure_memory,
            use_type_guidance=use_type_guidance,
        )
    )
    result_text = str(response.get("text") or "").strip()
    payload = response.get("parsed") if isinstance(response.get("parsed"), dict) else {}
    single_item = None
    plans_payload = payload.get("injection_plans")
    if isinstance(plans_payload, list):
        for candidate_item in plans_payload:
            if isinstance(candidate_item, dict) and _step6_to_int(candidate_item.get("step_id")) == sid:
                single_item = candidate_item
                break
    elif isinstance(payload, dict):
        single_item = payload
    plan = _step6_normalize_plan_item(single_item, fallback_candidate=target_candidate)
    if plan is None:
        plan = _step6_normalize_plan_item({}, fallback_candidate=target_candidate)
    return {
        "selected_primary_step": sid if isinstance(plan, dict) else None,
        "selected_primary_message": plan.get("message") if isinstance(plan, dict) else None,
        "plan": plan,
        "raw": result_text,
        "usage": response.get("usage") or _empty_usage(),
    }


def step6_predict_final_answer(
    history_text,
    question,
    ground_truth,
    candidate_set,
    dag_graph,
    raw_history_text=None,
    failure_memory=None,
):
    _ = dag_graph
    candidate_steps = candidate_set.get("candidate_error_steps", [])
    if not isinstance(candidate_steps, list):
        candidate_steps = []
    avoided_steps, avoided_messages = _failure_memory_avoid_keys(failure_memory)
    selected_primary_step = None
    for item in candidate_steps:
        if not isinstance(item, dict):
            continue
        sid = normalize_step(item.get("step_id"))
        if sid is None:
            continue
        message_idx = _extract_message_index(item.get("message"))
        if sid in avoided_steps or (message_idx is not None and message_idx in avoided_messages):
            continue
        selected_primary_step = sid
        if selected_primary_step is not None:
            break
    if selected_primary_step is None:
        for item in candidate_steps:
            if not isinstance(item, dict):
                continue
            selected_primary_step = normalize_step(item.get("step_id"))
            if selected_primary_step is not None:
                break
        if selected_primary_step is None:
            return {
                "final": {"selected_primary_step": None, "selected_primary_message": None, "injection_plans": []},
                "raw": "",
            }
    generated = step6_generate_plan_for_candidate(
        history_text=history_text,
        question=question,
        ground_truth=ground_truth,
        candidate_set=candidate_set,
        target_step_id=selected_primary_step,
        raw_history_text=raw_history_text,
        failure_memory=failure_memory,
    )
    plan = generated.get("plan")
    plans = [plan] if isinstance(plan, dict) else []
    selected_primary_step = (
        generated.get("selected_primary_step")
        if generated.get("selected_primary_step") is not None
        else selected_primary_step
    )
    selected_primary_message = generated.get("selected_primary_message")
    return {
        "final": {
            "selected_primary_step": selected_primary_step,
            "selected_primary_message": selected_primary_message,
            "injection_plans": plans,
        },
        "raw": str(generated.get("raw") or ""),
        "usage": generated.get("usage") or _empty_usage(),
    }


def build_dag_graph(subtasks_agents, subtasks_edges, all_subtask_edges):
    return {
        "subtasks": subtasks_agents,
        "subtask_edges": subtasks_edges,
        "agent_edges": all_subtask_edges,
    }


def process_chief_payload(
    payload: dict[str, Any],
    *,
    model: str | None = None,
    compact_cfg: dict[str, Any] | None = None,
    failure_memory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _ensure_runtime(model=model)
    raw_history_text = payload.get("history") or []
    history_text = raw_history_text
    compact_meta = {
        "enabled": False,
        "original_steps": len(history_text) if isinstance(history_text, list) else 0,
        "used_steps": len(history_text) if isinstance(history_text, list) else 0,
        "original_total_chars": 0,
        "used_total_chars": 0,
    }
    if isinstance(history_text, list):
        compact_meta["original_total_chars"] = sum(len(str(x.get("content", ""))) for x in history_text if isinstance(x, dict))
        compact_meta["used_total_chars"] = compact_meta["original_total_chars"]
    if isinstance(compact_cfg, dict) and not compact_cfg.get("disable", False):
        history_text, compact_meta = _compact_history(
            history_text,
            max_steps=int(compact_cfg.get("max_steps", 60)),
            max_content_chars=int(compact_cfg.get("max_content_chars", 1800)),
            max_total_chars=int(compact_cfg.get("max_total_chars", 120000)),
        )
    question = str(payload.get("question") or "").strip()
    ground_truth = str(payload.get("ground_truth") or "").strip()
    subtasks, step1_raw, step1_usage = step1_generate_subtasks(history_text, question, ground_truth)
    edges_dict, step2_raw, step2_usage = step2_generate_subtasks_edges(history_text, question, ground_truth, subtasks)
    subtasks_agents, step3_raw, step3_usage = step3_generate_agents(history_text, question, ground_truth, subtasks)
    all_subtask_edges, step4_raw, step4_usage = step4_generate_agents_edges(history_text, question, ground_truth, subtasks_agents)
    dag_graph = build_dag_graph(subtasks_agents, edges_dict["subtasks_edges"], all_subtask_edges)
    candidate_set, step5_raw, step5_usage = step5_predict_candidate_set(history_text, question, ground_truth, dag_graph)
    final_pred = step6_predict_final_answer(
        history_text,
        question,
        ground_truth,
        candidate_set,
        dag_graph,
        raw_history_text=raw_history_text,
        failure_memory=failure_memory,
    )
    selected_primary_step = normalize_step(final_pred["final"].get("selected_primary_step"))
    selected_primary_message = _extract_message_index(final_pred["final"].get("selected_primary_message"))
    injection_plans = final_pred["final"].get("injection_plans", [])
    if not isinstance(injection_plans, list):
        injection_plans = []
    step6_usage = final_pred.get("usage") if isinstance(final_pred.get("usage"), dict) else _empty_usage()
    usage_summary = _merge_usage_blocks(
        step1_usage,
        step2_usage,
        step3_usage,
        step4_usage,
        step5_usage,
        step6_usage,
    )
    return {
        "file": payload.get("source_path", ""),
        "source_path": payload.get("source_path", ""),
        "instance_id": payload.get("instance_id"),
        "repo": payload.get("repo"),
        "base_commit": payload.get("base_commit"),
        "question": question,
        "history_compaction": compact_meta,
        "pred": {
            "primary_step": selected_primary_step,
            "primary_message": selected_primary_message,
            "plan_count": len(injection_plans),
        },
        "usage": usage_summary,
        "usage_by_stage": {
            "step1": step1_usage,
            "step2": step2_usage,
            "step3": step3_usage,
            "step4": step4_usage,
            "step5": step5_usage,
            "step6": step6_usage,
        },
        "ground_truth": ground_truth,
        "step1_raw": step1_raw,
        "step2_raw": step2_raw,
        "step3_raw": step3_raw,
        "step4_raw": step4_raw,
        "step5_raw": step5_raw,
        "step6_raw": final_pred.get("raw", ""),
        "dag_graph": dag_graph,
        "step5": candidate_set,
        "final_pred": final_pred["final"],
        "baseline_output": {
            "found_files": payload.get("found_files") or [],
            "found_modules": payload.get("found_modules") or [],
            "found_entities": payload.get("found_entities") or [],
        },
    }


def run_chief_static_for_record_dir(
    record_dir: str | Path,
    *,
    model: str | None = None,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    compact_cfg: dict[str, Any] | None = None,
    failure_memory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record_path = Path(record_dir).resolve()
    chief_input_path = record_path / "chief_compatible_history.json"
    if not chief_input_path.exists():
        raise FileNotFoundError(f"Missing CHIEF input file: {chief_input_path}")
    chief_payload = load_chief_history_json(chief_input_path)
    out_dir = Path(output_dir).resolve() if output_dir is not None else (record_path.parent / "chief_static").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    row_path = out_dir / "chief_result_row.json"
    if row_path.exists() and not overwrite:
        return json.loads(row_path.read_text(encoding="utf-8"))

    result = process_chief_payload(
        chief_payload,
        model=model,
        compact_cfg=compact_cfg,
        failure_memory=failure_memory,
    )
    (out_dir / "chief_result_row.json").write_text(json.dumps(relativize_payload(result), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "dag_graph.json").write_text(json.dumps(relativize_payload(result.get("dag_graph") or {}), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "candidate_set.json").write_text(json.dumps(relativize_payload(result.get("step5") or {}), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "final_pred.json").write_text(json.dumps(relativize_payload(result.get("final_pred") or {}), ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "instance_id": result.get("instance_id"),
        "source_path": result.get("source_path"),
        "primary_step": (result.get("pred") or {}).get("primary_step"),
        "primary_message": (result.get("pred") or {}).get("primary_message"),
        "plan_count": (result.get("pred") or {}).get("plan_count"),
        "candidate_count": len(((result.get("step5") or {}).get("candidate_error_steps") or [])),
        "usage": result.get("usage") if isinstance(result.get("usage"), dict) else _empty_usage(),
        "output_dir": str(out_dir),
    }
    (out_dir / "chief_summary.json").write_text(json.dumps(relativize_payload(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    return result
