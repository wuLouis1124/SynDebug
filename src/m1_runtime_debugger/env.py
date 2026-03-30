from __future__ import annotations

import json
import logging
import os
import re
import warnings
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
_OPENAI_JSON_PATCHED = False
_TIKTOKEN_PATCHED = False


def _simple_load_dotenv(path: Path, override: bool = False) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = value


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


def _extract_named_json_object(text: str, key: str) -> str | None:
    pattern = f'"{key}"'
    start = text.find(pattern)
    if start == -1:
        return None
    brace_start = text.find("{", start)
    if brace_start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for index in range(brace_start, len(text)):
        ch = text[index]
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
                return text[brace_start : index + 1]
    return None


def _coerce_ledger_entry(model: Any, text: str) -> Any | None:
    model_name = getattr(model, "__name__", "")
    if model_name != "LedgerEntry":
        return None
    candidate = _extract_json_object_text(text) or str(text or "")
    fields = {
        "is_request_satisfied": "bool",
        "is_in_loop": "bool",
        "is_progress_being_made": "bool",
        "next_speaker": "str",
        "instruction_or_question": "str",
    }
    payload: dict[str, Any] = {}
    for key, answer_type in fields.items():
        sub_obj = _extract_named_json_object(candidate, key)
        if not sub_obj:
            return None
        try:
            parsed = json.loads(_sanitize_json_text(sub_obj))
        except Exception:
            return None
        if not isinstance(parsed, dict):
            return None
        if answer_type == "bool":
            parsed["answer"] = bool(parsed.get("answer"))
        else:
            parsed["answer"] = str(parsed.get("answer", ""))
        parsed["reason"] = str(parsed.get("reason", ""))
        payload[key] = parsed
    try:
        return model.model_validate(payload)
    except Exception:
        return None


def install_openai_json_parse_patch() -> None:
    global _OPENAI_JSON_PATCHED
    if _OPENAI_JSON_PATCHED:
        return
    try:
        import openai._compat as openai_compat  # type: ignore
        import openai.lib._parsing._completions as openai_completions  # type: ignore
    except Exception:
        return

    original = getattr(openai_compat, "model_parse_json", None)
    if original is None:
        return
    if getattr(original, "__ase327_json_patch__", False):
        _OPENAI_JSON_PATCHED = True
        return

    def _wrapped_model_parse_json(model: Any, data: Any) -> Any:
        text = data.decode("utf-8", errors="ignore") if isinstance(data, bytes) else data
        try:
            return original(model, data)
        except Exception as exc:
            if not isinstance(text, str):
                raise
            candidates: list[str] = []
            seen: set[str] = set()

            def _add_candidate(value: str | None) -> None:
                if not value:
                    return
                normalized = value.strip()
                if not normalized or normalized in seen:
                    return
                seen.add(normalized)
                candidates.append(normalized)

            _add_candidate(text)
            extracted = _extract_json_object_text(text)
            _add_candidate(extracted)
            _add_candidate(_sanitize_json_text(text))
            if extracted and extracted != text:
                _add_candidate(_sanitize_json_text(extracted))

            last_error = exc
            for candidate in candidates:
                try:
                    return original(model, candidate)
                except Exception as parse_exc:
                    last_error = parse_exc

            coerced = _coerce_ledger_entry(model, text)
            if coerced is not None:
                return coerced
            raise last_error

    setattr(_wrapped_model_parse_json, "__ase327_json_patch__", True)
    openai_compat.model_parse_json = _wrapped_model_parse_json  # type: ignore[attr-defined]
    try:
        openai_completions.model_parse_json = _wrapped_model_parse_json  # type: ignore[attr-defined]
    except Exception:
        pass
    _OPENAI_JSON_PATCHED = True


def install_tiktoken_model_aliases() -> None:
    global _TIKTOKEN_PATCHED
    if _TIKTOKEN_PATCHED:
        return
    try:
        import tiktoken.model as tiktoken_model  # type: ignore
    except Exception:
        return

    model_to_encoding = getattr(tiktoken_model, "MODEL_TO_ENCODING", None)
    model_prefix_to_encoding = getattr(tiktoken_model, "MODEL_PREFIX_TO_ENCODING", None)
    if not isinstance(model_to_encoding, dict):
        return

    aliases = {
        "gpt-5-low": "cl100k_base",
        "gpt-5-medium": "cl100k_base",
        "gpt-5-high": "cl100k_base",
        "gpt-5.1-low": "cl100k_base",
        "gpt-5.1-medium": "cl100k_base",
        "gpt-5.1-high": "cl100k_base",
        "gpt-5.2-low": "cl100k_base",
        "gpt-5.2-medium": "cl100k_base",
        "gpt-5.2-high": "cl100k_base",
    }
    for model_name, encoding_name in aliases.items():
        model_to_encoding.setdefault(model_name, encoding_name)

    if isinstance(model_prefix_to_encoding, dict):
        model_prefix_to_encoding.setdefault("gpt-5.1-", "cl100k_base")
        model_prefix_to_encoding.setdefault("gpt-5.2-", "cl100k_base")
        model_prefix_to_encoding.setdefault("gpt-5-", "cl100k_base")

    _TIKTOKEN_PATCHED = True


def load_project_dotenv(override: bool = True) -> Path | None:
    try:
        from dotenv import load_dotenv  # type: ignore
        if ENV_PATH.exists():
            load_dotenv(ENV_PATH, override=override)
            install_tiktoken_model_aliases()
            install_openai_json_parse_patch()
            return ENV_PATH
    except Exception:
        pass
    _simple_load_dotenv(ENV_PATH, override=override)
    install_tiktoken_model_aliases()
    install_openai_json_parse_patch()
    return ENV_PATH if ENV_PATH.exists() else None


def configure_warning_filters() -> None:
    warning_rules = [
        (r"Instantiating MagenticOne without a code_executor is deprecated.*", DeprecationWarning),
        (r"No approval function set for CodeExecutorAgent.*", UserWarning),
        (r"Resolved model mismatch: .*", UserWarning),
        (r"Intervention handler on_response returned None.*", RuntimeWarning),
        (r"Pydantic serializer warnings:.*", UserWarning),
    ]
    for message, category in warning_rules:
        warnings.filterwarnings("ignore", message=message, category=category)

    class _TokenizerFallbackFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            message = str(record.getMessage() or "")
            return "not found. Using cl100k_base encoding." not in message

    trace_logger = logging.getLogger("autogen_core.trace")
    if not any(type(item).__name__ == "_TokenizerFallbackFilter" for item in trace_logger.filters):
        trace_logger.addFilter(_TokenizerFallbackFilter())


def env_get(name: str, default: Any = None, cast: Callable[[str], Any] | None = None) -> Any:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    if cast is None:
        return value
    try:
        return cast(value)
    except Exception:
        return default


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def logs_root() -> Path:
    return (PROJECT_ROOT / "logs").resolve()


def gaia_logs_root() -> Path:
    explicit = os.environ.get("M1_GAIA_LOG_ROOT")
    if explicit and explicit.strip():
        return Path(explicit.strip()).expanduser().resolve()
    return (logs_root() / "gaia").resolve()


def gaia_run_dir(run_label: str, round_tag: str | None = None) -> Path:
    run_dir = gaia_logs_root() / str(run_label)
    if round_tag is not None and str(round_tag).strip():
        run_dir = run_dir / str(round_tag).strip()
    return run_dir.resolve()


def gaia_websurfer_profile_dir() -> Path:
    return (gaia_logs_root() / "websurfer_profile").resolve()


def gaia_restored_session_dir() -> Path:
    return (gaia_logs_root() / "restored_session").resolve()
