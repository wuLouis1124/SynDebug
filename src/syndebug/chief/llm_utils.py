from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI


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


def _client_timeout_seconds() -> float:
    return _read_float_env("CHIEF_OPENAI_CLIENT_TIMEOUT_SEC", 180.0)


def _request_timeout_seconds() -> float:
    return _read_float_env("CHIEF_LLM_REQUEST_TIMEOUT_SEC", _client_timeout_seconds())


def _is_retryable_error(exc: Exception, *, json_mode: bool) -> bool:
    message = str(exc).lower()
    markers = [
        "502",
        "bad gateway",
        "gateway",
        "timeout",
        "timed out",
        "connection",
        "service unavailable",
        "temporarily unavailable",
        "rate limit",
        "429",
    ]
    if json_mode:
        markers.extend(
            [
                "empty json response",
                "json response root must be an object",
                "expecting value",
            ]
        )
    return any(marker in message for marker in markers)


def _chat_completion_with_retry(
    client: OpenAI,
    *,
    json_mode: bool,
    **request_kwargs: Any,
):
    max_attempts = max(1, _read_int_env("CHIEF_LLM_MAX_ATTEMPTS", 6))
    retry_base_sec = max(0.0, _read_float_env("CHIEF_LLM_RETRY_BASE_SEC", 2.0))
    request_timeout_sec = _request_timeout_seconds()

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            call_kwargs = dict(request_kwargs)
            if request_timeout_sec > 0 and "timeout" not in call_kwargs:
                call_kwargs["timeout"] = request_timeout_sec
            return client.chat.completions.create(**call_kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not _is_retryable_error(exc, json_mode=json_mode):
                raise
            delay = retry_base_sec * (2 ** (attempt - 1))
            jitter = random.uniform(0, min(1.0, delay * 0.25))
            sleep_sec = delay + jitter
            print(
                f"[CHIEF llm retry] attempt {attempt}/{max_attempts} failed with transient error; "
                f"sleep {sleep_sec:.1f}s"
            )
            time.sleep(sleep_sec)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("LLM call failed without exception detail.")


def make_openai_client(api_base: Optional[str] = None, api_key: Optional[str] = None) -> OpenAI:
    resolved_api_key = api_key or os.getenv("CHIEF_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not resolved_api_key:
        raise RuntimeError("CHIEF_API_KEY or OPENAI_API_KEY must be set to call semantic-generation prompts.")
    client_kwargs: Dict[str, Any] = {
        "api_key": resolved_api_key,
        "max_retries": max(0, _read_int_env("CHIEF_OPENAI_MAX_RETRIES", 2)),
    }
    client_timeout_sec = _client_timeout_seconds()
    if client_timeout_sec > 0:
        client_kwargs["timeout"] = client_timeout_sec
    base_url = api_base or os.getenv("CHIEF_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    if base_url:
        client_kwargs["base_url"] = base_url
    return OpenAI(**client_kwargs)


def _to_debug_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_to_debug_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_debug_jsonable(val) for key, val in value.items()}
    for attr in ("model_dump", "dict"):
        fn = getattr(value, attr, None)
        if callable(fn):
            try:
                return _to_debug_jsonable(fn())
            except Exception:
                pass
    if hasattr(value, "__dict__"):
        try:
            return _to_debug_jsonable(vars(value))
        except Exception:
            pass
    return repr(value)


def _content_text_and_debug(content: Any) -> Tuple[str, Any]:
    if content is None:
        return "", None
    if isinstance(content, str):
        return content, content
    if isinstance(content, list):
        text_parts: List[str] = []
        debug_parts: List[Any] = []
        for item in content:
            debug_item = _to_debug_jsonable(item)
            debug_parts.append(debug_item)
            if isinstance(item, str):
                if item.strip():
                    text_parts.append(item.strip())
                continue
            if isinstance(debug_item, dict):
                for key in ("text", "content", "value", "output"):
                    val = debug_item.get(key)
                    if isinstance(val, str) and val.strip():
                        text_parts.append(val.strip())
                        break
        return "\n".join(part for part in text_parts if part).strip(), debug_parts
    debug_content = _to_debug_jsonable(content)
    if isinstance(debug_content, dict):
        for key in ("text", "content", "value", "output"):
            val = debug_content.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip(), debug_content
    if isinstance(debug_content, str):
        return debug_content.strip(), debug_content
    return "", debug_content


def _extract_json_object_text(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return raw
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


def _try_parse_json_object(text: str) -> Tuple[Dict[str, Any] | None, str]:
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
            loaded = json.loads(candidate)
        except Exception as exc:
            last_error = str(exc)
            continue
        if isinstance(loaded, dict):
            return loaded, ""
        last_error = "json_root_not_object"
    return None, last_error


def _repair_json_response(
    *,
    client: OpenAI,
    model: str,
    raw_text: str,
    max_tokens: int,
) -> Dict[str, Any]:
    response = _chat_completion_with_retry(
        client,
        json_mode=True,
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You repair malformed JSON outputs. Return one strict JSON object only. "
                    "Preserve the original meaning and fields as much as possible. "
                    "If some field is missing or unreadable, use null, [], or {} instead of inventing facts."
                ),
            },
            {
                "role": "user",
                "content": f"Convert the following malformed JSON-like text into one strict JSON object only:\n\n{raw_text}",
            },
        ],
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    choices = getattr(response, "choices", None) or []
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None) if choice is not None else None
    content = getattr(message, "content", None) if message is not None else None
    text, content_debug = _content_text_and_debug(content)
    parsed, parse_error = _try_parse_json_object(text)
    debug: Dict[str, Any] = {
        "model": model,
        "finish_reason": getattr(choice, "finish_reason", None) if choice is not None else None,
        "message": _to_debug_jsonable(message),
        "content_debug": content_debug,
        "response_format": {"type": "json_object"},
    }
    return {
        "text": text.strip(),
        "parsed": parsed,
        "parse_error": parse_error,
        "debug": debug,
        "response": _to_debug_jsonable(response),
    }


def chat_once_detailed(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1600,
) -> Dict[str, Any]:
    response = _chat_completion_with_retry(
        client,
        json_mode=False,
        model=model,
        messages=messages,
        max_tokens=max_tokens,
    )
    choices = getattr(response, "choices", None) or []
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None) if choice is not None else None
    content = getattr(message, "content", None) if message is not None else None
    text, content_debug = _content_text_and_debug(content)
    debug: Dict[str, Any] = {
        "model": model,
        "finish_reason": getattr(choice, "finish_reason", None) if choice is not None else None,
        "message": _to_debug_jsonable(message),
        "content_debug": content_debug,
    }
    for attr in ("refusal", "tool_calls", "parsed"):
        if message is not None and hasattr(message, attr):
            debug[attr] = _to_debug_jsonable(getattr(message, attr))
    return {
        "text": text.strip(),
        "debug": debug,
        "response": _to_debug_jsonable(response),
    }


def chat_once_json_detailed(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1600,
) -> Dict[str, Any]:
    response = _chat_completion_with_retry(
        client,
        json_mode=True,
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    choices = getattr(response, "choices", None) or []
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None) if choice is not None else None
    content = getattr(message, "content", None) if message is not None else None
    text, content_debug = _content_text_and_debug(content)
    parsed, parse_error = _try_parse_json_object(text)
    debug: Dict[str, Any] = {
        "model": model,
        "finish_reason": getattr(choice, "finish_reason", None) if choice is not None else None,
        "message": _to_debug_jsonable(message),
        "content_debug": content_debug,
        "response_format": {"type": "json_object"},
    }
    for attr in ("refusal", "tool_calls", "parsed"):
        if message is not None and hasattr(message, attr):
            debug[attr] = _to_debug_jsonable(getattr(message, attr))
    if parsed is None and text.strip():
        repaired = _repair_json_response(client=client, model=model, raw_text=text, max_tokens=max_tokens)
        debug["json_repair"] = {
            "text": repaired.get("text") or "",
            "parse_error": repaired.get("parse_error") or "",
            "debug": repaired.get("debug"),
        }
        if isinstance(repaired.get("parsed"), dict):
            parsed = repaired["parsed"]
            parse_error = ""
    return {
        "text": text.strip(),
        "parsed": parsed,
        "parse_error": parse_error,
        "debug": debug,
        "response": _to_debug_jsonable(response),
    }


def chat_once(client: OpenAI, model: str, messages: List[Dict[str, str]], max_tokens: int = 1600) -> str:
    return chat_once_detailed(client=client, model=model, messages=messages, max_tokens=max_tokens)["text"]


def parse_llm_json_relaxed(text: str) -> Dict[str, Any] | None:
    parsed, _ = _try_parse_json_object(text)
    return parsed
