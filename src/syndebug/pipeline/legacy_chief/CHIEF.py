import os
import time
import re
import json
import random
from pathlib import Path
from tqdm import tqdm
from openai import OpenAI
import argparse
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).with_name(".env"))
except Exception:
    pass

MODEL_NAME = None
client = None

DEBUG_MODE = True
DEBUG_SAMPLE_LIMIT = 1


def _compact_text_block(text: str, max_chars: int) -> str:
    """Remove extreme blobs and truncate long content blocks."""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return ""

    # Remove data-URI base64 blobs and ultra-long base64-like chunks.
    text = re.sub(
        r"(?is)data:image/[a-z0-9.+-]+;base64,[a-z0-9+/=\s]+",
        "[IMAGE_BLOB_REMOVED]",
        text,
    )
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
    history: list,
    *,
    max_steps: int,
    max_content_chars: int,
    max_total_chars: int,
) -> tuple[list, dict]:
    """Compact CHIEF history while preserving step/role/content schema."""
    if not isinstance(history, list):
        return [], {
            "enabled": True,
            "original_steps": 0,
            "used_steps": 0,
            "original_total_chars": 0,
            "used_total_chars": 0,
        }

    original_steps = len(history)
    original_total_chars = 0
    for item in history:
        if isinstance(item, dict):
            original_total_chars += len(str(item.get("content", "")))

    selected = history
    if isinstance(max_steps, int) and max_steps > 0 and len(history) > max_steps:
        # Keep a small prefix for setup + most recent tail for failure context.
        if max_steps >= 8:
            head = 3
            tail = max_steps - head
            selected = history[:head] + history[-tail:]
        else:
            selected = history[-max_steps:]

    compacted = []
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

    meta = {
        "enabled": True,
        "original_steps": original_steps,
        "used_steps": len(compacted),
        "original_total_chars": original_total_chars,
        "used_total_chars": used_total_chars,
    }
    return compacted, meta

def _extract_gaia_question(text: str) -> str:
    """Best-effort extract the GAIA 'Question:' section from a prompt-like blob."""
    if not text:
        return ""
    m = re.search(r"(?is)\nQuestion:\s*\n\s*(.+?)(?:\n\s*\n|\Z)", text)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(?im)^Question:\s*(.+)$", text)
    if m2:
        return m2.group(1).strip()
    return ""


def _message_content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    chunks.append(item.strip())
                continue
            if isinstance(item, dict):
                text_value = item.get("text")
                if isinstance(text_value, str) and text_value.strip():
                    chunks.append(text_value.strip())
                    continue
                if isinstance(item.get("content"), str) and str(item.get("content")).strip():
                    chunks.append(str(item.get("content")).strip())
                    continue
                dumped = json.dumps(item, ensure_ascii=False)
                if dumped.strip():
                    chunks.append(dumped)
                continue
            dumped = str(item)
            if dumped.strip():
                chunks.append(dumped.strip())
        return "\n".join(chunks).strip()
    if isinstance(content, dict):
        text_value = content.get("text")
        if isinstance(text_value, str) and text_value.strip():
            return text_value
        content_value = content.get("content")
        if isinstance(content_value, str) and content_value.strip():
            return content_value
        return json.dumps(content, ensure_ascii=False)
    if content is None:
        return ""
    return str(content)


def load_gaia_llm_record_jsonl(path: str) -> dict:
    """
    Convert a GAIA record-mode `llm_record.jsonl` into a CHIEF-style single-sample dict.

    Output schema (minimal):
      {
        "history": [{"content": "...", "role": "...", "step": "step0"}, ...],
        "question": "...",
        "ground_truth": "",
      }

    Requirements from your workflow:
      - history[*].content is the *combined* input+output text for each LLM call.
      - history[*].role uses GAIA message `source`.
    """
    events = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                continue

    history = []
    question = ""
    for i, ev in enumerate(events):
        req = ev.get("request", {}) if isinstance(ev, dict) else {}
        resp = ev.get("response", {}) if isinstance(ev, dict) else {}

        msgs = req.get("messages", [])
        if not isinstance(msgs, list):
            msgs = []

        # Derive "role" from message source (use the last message as the caller).
        role = "unknown"
        if msgs:
            last = msgs[-1]
            if isinstance(last, dict):
                if isinstance(last.get("source"), str) and last["source"].strip():
                    role = last["source"].strip()
                elif isinstance(last.get("role"), str) and last["role"].strip():
                    role = last["role"].strip()

        # Best-effort question extraction from the first prompt-like user message.
        if not question and msgs:
            first_msg = msgs[0]
            if isinstance(first_msg, dict):
                first_text = _message_content_to_text(first_msg.get("content", ""))
                question = _extract_gaia_question(first_text)
                if not question:
                    pr_match = re.search(
                        r"(?is)<pr_description>\s*(.*?)\s*</pr_description>",
                        first_text,
                    )
                    if pr_match and pr_match.group(1).strip():
                        pr_desc = _compact_text_block(pr_match.group(1).strip(), 1200)
                        question = (
                            "Implement repository changes to satisfy this PR description:\n"
                            + pr_desc
                        )
                if not question and first_text.strip():
                    question = _compact_text_block(first_text.strip(), 1200)

        # Combine input/output text into a single content blob.
        input_blocks = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            c = _message_content_to_text(m.get("content"))
            if c.strip():
                input_blocks.append(c.strip())
        input_text = "\n\n".join(input_blocks).strip()

        output_text = ""
        if isinstance(resp, dict):
            c = resp.get("content")
            if isinstance(c, str):
                output_text = c
            else:
                output_text = json.dumps(resp, ensure_ascii=False)
        else:
            output_text = str(resp)

        combined = f"[INPUT]\n{input_text}\n\n[OUTPUT]\n{output_text}".strip()

        step_idx = ev.get("step_idx") if isinstance(ev, dict) else None
        step_id = step_idx if isinstance(step_idx, int) else i
        history.append({"content": combined, "role": role, "step": f"step{step_id}"})

    return {
        "history": history,
        "question": question,
        "ground_truth": "",
        "source_path": path,
    }

def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _safe_filename_token(text: str, default: str = "item") -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip())
    token = token.strip("._-")
    return token or default


def _derive_sample_tag(llm_record_path: str) -> str:
    p = Path(llm_record_path).resolve()
    parts = list(p.parts)
    # .../<run_id>/record/llm/llm_record.jsonl -> tag=<run_id>
    if len(parts) >= 3 and p.parent.name == "llm" and p.parent.parent.name == "record":
        return p.parent.parent.parent.name
    return p.stem

def normalize_agent(x):
    return re.sub(r"\s+", " ", str(x)).strip().lower() if x else None


def normalize_step(x):

    try:
        return int(float(str(x).strip()))
    except:
        return None


def _safe_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def _safe_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"true", "yes", "1"}:
            return True
        if s in {"false", "no", "0"}:
            return False
    return False


def _candidate_loop_priority(loop_issue: dict) -> int:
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


def _candidate_step_sort_key(step_obj: dict):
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

    # Higher priority first for diagnostic-driven interventions.
    # 1) Irrecoverable blockers
    # 2) Loop entry/exit/internal severity
    # 3) Downstream impact
    # 4) Data issue severity
    # 5) Confidence
    # 6) Earlier step id as tie-breaker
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


def _rank_candidate_error_steps(steps: list) -> list:
    if not isinstance(steps, list):
        return []

    best_by_sid = {}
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

def build_client() -> OpenAI:
    api_key = os.getenv("CHIEF_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError(
            "Missing CHIEF_API_KEY / OPENAI_API_KEY. Please set one before running:\n"
            "  export CHIEF_API_KEY=your_api_key"
        )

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
    client_kwargs = {
        "api_key": api_key.strip(),
        "max_retries": client_max_retries,
    }
    if client_timeout_sec > 0:
        client_kwargs["timeout"] = client_timeout_sec

    base_url = os.getenv("CHIEF_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    if base_url and base_url.strip():
        client_kwargs["base_url"] = base_url.strip()
        return OpenAI(**client_kwargs)

    return OpenAI(**client_kwargs)


def call_llm(
    client: OpenAI,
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
            request_kwargs = {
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
            resp = client.chat.completions.create(
                **request_kwargs,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_exc = e
            if attempt >= max_attempts or not _is_retryable(e):
                raise
            delay = retry_base_sec * (2 ** (attempt - 1))
            jitter = random.uniform(0, min(1.0, delay * 0.25))
            sleep_sec = delay + jitter
            print(
                f"[LLM retry] attempt {attempt}/{max_attempts} failed with transient error; "
                f"sleep {sleep_sec:.1f}s"
            )
            time.sleep(sleep_sec)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("LLM call failed without exception detail.")


def call_llm_json(
    client: OpenAI,
    model: str,
    prompt: str,
    temperature: float = 0.0,
) -> dict:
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
        out = []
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

    def _parse_json_object_text(text: str) -> tuple[dict | None, str]:
        raw = str(text or "").strip()
        if not raw:
            return None, "empty_json_response"
        candidates = []
        seen = set()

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

    def _repair_json_object_text(text: str) -> tuple[dict | None, str]:
        repair_kwargs = {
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
        response = client.chat.completions.create(**repair_kwargs)
        repaired_text = response.choices[0].message.content or ""
        return _parse_json_object_text(repaired_text)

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
            request_kwargs = {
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
            resp = client.chat.completions.create(**request_kwargs)
            content = resp.choices[0].message.content or ""
            payload, parse_error = _parse_json_object_text(content)
            if payload is None:
                payload, repair_error = _repair_json_object_text(content)
                parse_error = repair_error or parse_error
            if not isinstance(payload, dict):
                raise ValueError(parse_error or "JSON response root must be an object.")
            return {"text": content, "parsed": payload}
        except Exception as e:
            last_exc = e
            if attempt >= max_attempts or not _is_retryable(e):
                raise
            delay = retry_base_sec * (2 ** (attempt - 1))
            jitter = random.uniform(0, min(1.0, delay * 0.25))
            sleep_sec = delay + jitter
            print(
                f"[LLM retry] attempt {attempt}/{max_attempts} failed with transient error; "
                f"sleep {sleep_sec:.1f}s"
            )
            time.sleep(sleep_sec)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("LLM JSON call failed without exception detail.")

def call_model(prompt):
    return call_llm(client=client, model=MODEL_NAME, prompt=prompt, temperature=0.0)


def call_model_json(prompt):
    return call_llm_json(client=client, model=MODEL_NAME, prompt=prompt, temperature=0.0)


def call_step6_model(prompt):
    step6_model = os.getenv("CHIEF_STEP6_MODEL") or os.getenv("CHIEF_ORACLE_MODEL") or MODEL_NAME
    return call_llm(client=client, model=step6_model, prompt=prompt, temperature=0.0)


def call_step6_model_json(prompt):
    step6_model = os.getenv("CHIEF_STEP6_MODEL") or os.getenv("CHIEF_ORACLE_MODEL") or MODEL_NAME
    return call_llm_json(client=client, model=step6_model, prompt=prompt, temperature=0.0)

def step1_generate_subtasks(history_text, question, ground_truth):
    _ = ground_truth
    prompt = (
        "You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real-world problem.\n"
        f"The problem is: {question}\n"
        "Scenario context: this trace is converted from GAIA Magentic-One record-mode llm_record events and is used for replay-oriented failure analysis.\n"
        "Do not assume access to the final correct answer. Infer expected subtask behavior only from the trajectory and task statement.\n\n"
        "Here is the conversation in JSON format:\n"
        + str(history_text)
        + f"\n\nThere are total {len(history_text)} steps.\n"
        "Each entry schema is:\n"
        "- step: step index string like 'step12'\n"
        "- role: source/agent name\n"
        "- content: combined text with [INPUT] and [OUTPUT]\n\n"
        "Based on this conversation, please decompose the reasoning into semantic subtasks.\n"
        "You must perform a self-reflection process to optimize your decomposition:\n"
        "1. Draft Optimization: propose an initial set of subtasks.\n"
        "2. Evidence Alignment: ensure each subtask’s step range aligns with the dialogue.\n"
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
        "Loop detection rule: If steps show repeated reasoning patterns, retrying similar approaches, or cyclic agent/tool calls, mark them as loop-related. Otherwise set loop_role = none and loop_group_id = null.\n\n"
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
    for i, item in enumerate(raw_subtasks):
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

        subtasks.append({
            "id": f"S{i + 1}",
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
            }
        })
    return subtasks, result_text

def step2_generate_subtasks_edges(history_text, question, ground_truth, subtasks):
    _ = ground_truth
    prompt = (
        "You are an expert in causal reasoning and multi-agent task analysis.\n"
        f"The problem is: {question}\n"
        "Scenario context: this trace is converted from GAIA Magentic-One record-mode llm_record events and is used for replay-oriented failure analysis.\n"
        "Do not assume access to the final correct answer. Trace dependencies using only the trajectory and the supplied subtask decomposition.\n\n"
        "Here is the conversation in JSON format:\n"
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
        "    producer_steps: [0, 1, 2]   # integer step indices, no 'step' prefix, no quotes\n"
        "    producer_agents: [\"agent1\", \"agent2\"]\n"
        "  downstream_usage:\n"
        "  - data_item: \"...\"\n"
        "    consumer_steps: [3, 4]      # integer step indices, no 'step' prefix, no quotes\n"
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
        "  likely_effect_on_to: ...\n"
        "- type: ... (you may add more items, or output no items if there is no failure mode)\n\n"
        "Guidelines:\n"
        "- Use ONLY the subtask ids listed above (S1, S2, ...) in the 'From' and 'To' fields. Do NOT use step numbers like 'step0'.\n"
        "- For Data_Transfer, identify key information produced in the upstream subtask and how it is used in the downstream subtask.\n"
        "- You may output zero, one, or multiple '- data_item' entries under upstream_output and downstream_usage.\n"
        "- Each edge block must follow the exact field names and structure above.\n"
        "- Return strict JSON only with root object:\n"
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
        normalized_edges.append({
            "from": str(item.get("from") or "").strip(),
            "to": str(item.get("to") or "").strip(),
            "type": str(item.get("type") or "").strip(),
            "strength": float(item.get("strength") or 0.0),
            "explanation": str(item.get("explanation") or "").strip(),
            "failure_modes": [fm for fm in failure_modes if isinstance(fm, dict)],
            "data_transfer": {
                "upstream_output": [x for x in (data_transfer.get("upstream_output") or []) if isinstance(x, dict)],
                "downstream_usage": [x for x in (data_transfer.get("downstream_usage") or []) if isinstance(x, dict)],
                "consistency_score": float(data_transfer.get("consistency_score") or 0.0)
            }
        })

    return {"subtasks_edges": normalized_edges}, raw


def step3_generate_agents(history_text, question, ground_truth, subtasks):
    subtask_lines = []
    for s in subtasks:
        subtask_lines.append(
            f"- id: {s.get('id')}, name: {s.get('name')}, step_range: {s.get('step_range')}"
        )
    subtasks_text = "\n".join(subtask_lines)
    _ = ground_truth

    prompt = (
        "You are an AI assistant tasked with analyzing multi-agent execution traces.\n"
        f"The problem is: {question}\n"
        "Scenario context: this trace is converted from GAIA Magentic-One record-mode llm_record events and is used for replay-oriented failure analysis.\n"
        "Do not assume access to the final correct answer. Infer agent intent and interaction patterns only from the trajectory.\n\n"
        "Here is the conversation in JSON format:\n"
        + str(history_text)
        + f"\n\nThere are total {len(history_text)} steps.\n"
        "Each entry contains step/role/content where role is the source and content is [INPUT]+[OUTPUT].\n\n"
        "Below are the subtasks :\n"
        + str(subtasks_text)
        + "\n\nYour job:\n"
          "1. For each subtask, identify the agents that actively perform actions within its step_range.\n"
          "2. Summarize each agent's behavior into Action / Observation / Thought / Result.\n"
          "3. Within each subtask, identify step-level data flows: which step produces a data_item and which later step(s) consume it.\n\n"
        "For EACH subtask, you MUST answer in the following strict format:\n\n"
        "The Subtask Name: (must exactly match one of the given subtask names)\n"
        "Agents:\n"
        "- Agent: <agent_name>\n"
        "  -- Action: <what this agent did>\n"
        "  -- Observation: <what they saw>\n"
        "  -- Thought: <their reasoning>\n"
        "  -- Result: <their output>\n"
        "(repeat '- Agent' blocks if multiple agents in this subtask)\n"
        "Data_Flow:\n"
        "- from_step: <integer step id where the data is produced>\n"
        "  to_step: <integer step id where the data is used>\n"
        "  source_agent: <agent name in the from_step>\n"
        "  target_agent: <agent name in the to_step>\n"
        "  data_item: \"short description of the data (e.g., 'distance=30' or 'parsed_goal')\"\n"
        "  data_type: \"text/numeric/list/boolean\"\n"
        "  transformation: \"how the data is transformed (e.g., parsing/normalization/aggregation)\"\n"
        "  correctness: \"correct/misinterpreted/misused\"\n"
        "  confidence: 0.xx\n"
        "(repeat '- from_step' blocks if there are multiple data flows; if no data flow, you may output 'Data_Flow: []')\n\n"
        "Guidelines:\n"
        "- Only use steps inside the subtask's step_range when constructing Agents and Data_Flow.\n"
        "- Data_Flow should capture meaningful data passing from one step to another (within the same subtask).\n"
        "- You may output zero, one, or multiple Data_Flow items.\n"
        "- Do NOT add extra fields. Use only the structure given above.\n\n"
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
    for s in subtasks:
        name = s.get("name") or s.get("Subtask Name")
        parsed = parsed_by_name.get(name, {"agents": [], "data_flow": []})
        merged = {
            "id": s.get("id"),
            "name": name,
            "step_range": s.get("step_range"),
            "oracle": s.get("oracle"),
            "evidence": s.get("evidence"),
            "loop_info": s.get("loop_info"),
            "agents": parsed["agents"],
            "data_flow": parsed["data_flow"],
        }
        subtasks_agents.append(merged)

    return subtasks_agents, result_text

def step4_generate_agents_edges(history_text, question, ground_truth, subtasks_agents):
    subtask_agent_lines = []
    for s in subtasks_agents:
        agent_names = [a.get("agent") or a.get("Agent") or "" for a in s.get("agents", [])]
        agent_names = [a for a in agent_names if a]
        subtask_agent_lines.append(
            f"- id: {s.get('id')}, name: {s.get('name')}, step_range: {s.get('step_range')}, agents: {agent_names}"
        )

    subtasks_agents_text = "\n".join(subtask_agent_lines)
    _ = ground_truth

    prompt = (
        "You are an expert in causal reasoning and multi-agent task analysis.\n"
        f"The problem is: {question}\n"
        "Scenario context: this trace is converted from GAIA Magentic-One record-mode llm_record events and is used for replay-oriented failure analysis.\n"
        "Do not assume access to the final correct answer. Assign failure modes using only the observed trajectory and agent dependencies.\n\n"
        "Here is the conversation in JSON format:\n"
        + str(history_text)
        + f"\n\nThere are total {len(history_text)} steps.\n"
        "Each entry contains step/role/content where role is the source and content is [INPUT]+[OUTPUT].\n\n"
        "Below are the subtasks with their agents:\n"
        + str(subtasks_agents_text)
        + "\n\nYour job:\n"
          "- For each subtask, construct causal edges BETWEEN agents inside this subtask only.\n"
          "- Do NOT create edges across different subtasks.\n"
          "- Use the agent-level DAG to describe how observations, reasoning, and decisions flow from one agent to another.\n\n"
        "For EACH subtask, you MUST output in the following strict format:\n\n"
        "The Subtask Name: <must exactly match one of the given subtask names>\n"
        "Agents_edges:\n"
        "- From_agent: <agent name>\n"
        "  To_agent: <agent name>\n"
        "  agent_dependency_type: obs_dependency / reasoning_continuation / decision_dependency / environment_feedback / memory_ref / loop_control\n"
        "  agent_strength: 0.xx\n"
        "  agent_explanation: one or two sentences explaining why this dependency exists, with specific referenced steps.\n"
        "  agent_failure_modes:\n"
        "    - type: loop_issue / data_issue / irrecoverability_issue\n"
        "      description: short description of the potential failure along this edge.\n"
        "      severity: 0.xx\n"
        "      if_from_agent_wrong: what happens if the FROM agent makes a wrong decision or produces wrong information here.\n"
        "      likely_effect_on_to_agent: how this will affect the TO agent's reasoning or decision.\n"
        "    - type: ... (optional additional items; you may output zero, one, or multiple failure modes)\n\n"
        "Guidelines for failure mode types:\n"
        "- loop_issue: use this when the FROM agent's behavior may cause entering, reinforcing, or exiting an unnecessary loop within this subtask.\n"
        "- data_issue: use this when the FROM agent misinterprets, fabricates, or misuses data that is passed to the TO agent.\n"
        "- irrecoverability_issue: use this when the FROM agent's mistake makes it hard or impossible for downstream agents to recover the correct reasoning path.\n"
        "- You may output zero, one, or multiple agent_failure_modes for each edge, but each 'type' must be one of: loop_issue, data_issue, irrecoverability_issue.\n"
        "- Do NOT add extra fields beyond the structure given above.\n\n"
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
        all_subtask_edges.append({
            "The Subtask Name": str(item.get("name") or "").strip(),
            "Agents_edges": [edge for edge in (item.get("agents_edges") or []) if isinstance(edge, dict)]
        })

    return all_subtask_edges, result_text

def step5_predict_candidate_set(history_text, question, ground_truth, dag_graph):
    _ = ground_truth
    prompt = f"""You are an AI assistant analyzing a multi-agent trajectory for a real-world task.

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

In other words, identify the steps whose message content, if replaced with an ideal oracle message, is most likely to change the downstream trajectory, repair the failure path, or validate the localization.

Focus on these four candidate types:

1. branch_control
- Steps that make decisions, issue instructions, update plans, update ledgers, assign work, or choose the next action.
- These steps typically control downstream trajectory direction.
- Pay special attention to orchestrator plans, summaries, assignments, route switches, and strategy commitments.

2. wrong_information
- Steps that misuse, misinterpret, fabricate, or prematurely solidify information as fact.
- Pay special attention to information that is later reused and contaminates downstream reasoning.

3. bad_loop_entry
- Steps that push the system into an unproductive loop, repeated failed retrieval, repeated failed execution, or repeated low-value exploration.
- Do not treat every step inside a loop as equally important. Prefer the entry step that caused the loop.

4. recovery_suppression
- Steps where a recovery opportunity, alternate path, or correction signal already exists, but the step fails to follow the existing plan, instruction, or decision, and instead keeps the system on the wrong path.

Analysis requirements:
1. Understand the trajectory globally.
- Understand the solution flow, task decomposition, agent roles, and failure propagation path.

2. Use the reasoning graph.
- Use subtask.loop_info and agent_edges to identify loop structure (entry / internal / exit).
- Use data_transfer and step-level data flow, if available, to trace how key information is produced, propagated, misused, or contaminated.
- Do not focus only on the final answer step. Prefer steps whose replacement is likely to change downstream behavior.

3. Optimize for intervention value, not unique blame.
- The goal is not to find a unique root cause.
- A step may belong to multiple candidate types.
- The candidate set should cover different high-value intervention positions, such as upstream branch-control points, midstream information contamination points, loop entry points, and recovery-suppression points.

4. Judge the following for each candidate:
- Does this step control downstream branching?
- Does this step first solidify wrong information that later gets reused?
- Does this step cause entry into a bad loop?
- Does this step suppress an available recovery path?
- If the message content at this step were replaced, would the downstream trajectory likely change?

5. Exclude low-value candidates unless they clearly change downstream behavior:
- pure final-answer steps
- pure tool-error steps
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
    explanation: brief explanation of whether the data is fabricated, misinterpreted, misused, or has no major issue.
  irrecoverability_issue:
    is_irrecoverable: true/false
    reason: brief explanation of whether this step makes the correct path hard to recover; if it only suppresses recovery without fully blocking it, say that here.
  impact:
    affected_steps: [step_id_1, step_id_2, ...]
    impact_score: 0.xx
  information:
    input: <key upstream information or context received by this step>
    output: <key published information, decision, instruction, or conclusion from this step>
  confidence: 0.xx
...

Output requirements:
- Output at least 8 candidate error steps; 8-10 is preferred.
- confidence is the static intervention score for this candidate in the original trajectory. Use it to estimate how promising this step is as an oracle-replacement target before any replay. Higher confidence means replacing this step is more likely to change downstream behavior, repair the failure path, or validate the localization. Use the [0,1] range meaningfully.
- A step may belong to multiple candidate types.
- Candidate Error Steps do not need to be ranked by unique blame.
- Prioritize intervention coverage and trajectory-edit value.
- If multiple steps are plausibly useful, keep them.
- Ensure each major failure propagation chain contributes at least one earliest branch-control candidate whenever such a step exists.
- If a step is only inside a loop but the real issue is the loop entry, prefer the entry step.
- If a step is only a late visible symptom but an earlier decision, summary, or instruction would change the trajectory, prefer the earlier high-leverage step.
- Do not use special symbols, do not add extra commentary, and do not output fields beyond the schema above.
- Return strict JSON only with root object:
{{
  "candidate_error_subtasks": ["S1", "S2"],
  "candidate_error_agents": ["Orchestrator"],
  "candidate_error_steps": [
    {{
      "step_id": 12,
      "agent_in_step": ["Orchestrator"],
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
        candidate_error_steps.append({
            "step_id": step_id,
            "agent_in_step": [str(x).strip() for x in (item.get("agent_in_step") or []) if str(x).strip()],
            "candidate_type": [str(x).strip() for x in (item.get("candidate_type") or []) if str(x).strip()],
            "loop_issue": item.get("loop_issue") if isinstance(item.get("loop_issue"), dict) else {},
            "data_issue": item.get("data_issue") if isinstance(item.get("data_issue"), dict) else {},
            "irrecoverability_issue": item.get("irrecoverability_issue") if isinstance(item.get("irrecoverability_issue"), dict) else {},
            "impact": item.get("impact") if isinstance(item.get("impact"), dict) else {},
            "information": item.get("information") if isinstance(item.get("information"), dict) else {},
            "confidence": float(item.get("confidence") or 0.0),
        })

    candidate_error_steps = _rank_candidate_error_steps(candidate_error_steps)[:10]

    return {
        "candidate_error_subtasks": candidate_error_subtasks,
        "candidate_error_agents": candidate_error_agents,
        "candidate_error_steps": candidate_error_steps,
    }, result_text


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
    m = re.search(r"(?is)\[INPUT\]\s*(.*?)\s*\[OUTPUT\]\s*(.*)\Z", text)
    if not m:
        return text, ""
    return m.group(1).strip(), m.group(2).strip()


def _step6_localize_candidates(history_text, candidate_set, raw_history_text=None):
    candidate_steps = candidate_set.get("candidate_error_steps", [])
    if not isinstance(candidate_steps, list):
        candidate_steps = []

    source_history = raw_history_text if isinstance(raw_history_text, list) else history_text
    history_by_step = {}
    if isinstance(source_history, list):
        for idx, item in enumerate(source_history):
            if not isinstance(item, dict):
                continue
            sid = normalize_step(item.get("step"))
            if sid is None:
                sid = idx
            history_by_step[sid] = {
                "step_id": sid,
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

        localized_candidates.append({
            "step_id": sid,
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
        })

    return localized_candidates, source_history


def _step6_render_full_history(history_rows):
    if not isinstance(history_rows, list) or not history_rows:
        return "(no trajectory available)"
    blocks = []
    for idx, row in enumerate(history_rows[:200]):
        if not isinstance(row, dict):
            continue
        sid = normalize_step(row.get("step"))
        if sid is None:
            sid = idx
        role = str(row.get("role", "")).strip() or "unknown"
        content = _compact_text_block(str(row.get("content", "")), 900)
        blocks.append(f"[Step {sid}] role={role}\n{content}")
    return "\n\n".join(blocks) if blocks else "(no trajectory available)"


def _step6_render_candidate_block(candidate):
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
            f"agent_in_step: {json.dumps(candidate.get('agent_in_step', []), ensure_ascii=False)}",
            f"candidate_type: {json.dumps(candidate.get('candidate_type', []), ensure_ascii=False)}",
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
    candidate_types = []
    if isinstance(raw_types, list):
        candidate_types = [str(item).strip() for item in raw_types if str(item).strip()]
    priority = [
        "bad_loop_entry",
        "recovery_suppression",
        "wrong_information",
        "branch_control",
    ]
    for item in priority:
        if item in candidate_types:
            return item
    return candidate_types[0] if candidate_types else "branch_control"


def _step6_render_failure_memory_block(failure_memory):
    if not isinstance(failure_memory, dict) or not failure_memory:
        return "(no prior failure memory available)"
    return json.dumps(failure_memory, ensure_ascii=False, indent=2)


def _step6_type_guidance(candidate):
    primary_type = _step6_primary_candidate_type(candidate)
    shared_rules = [
        "- The intervention must be locally faithful to the target step.",
        "- It must change downstream behavior, not just restate the original content.",
        "- It should prefer a concrete next action over abstract replanning.",
        "- It must avoid previously failed answers, paths, hosts, queries, or tools listed in failure memory.",
    ]
    type_specific = {
        "bad_loop_entry": [
            "- Stop the current failed loop explicitly.",
            "- Do not send the trajectory back to the same failed host/query/tool path.",
            "- Force one concrete alternative action immediately.",
            "- If the first alternative may fail, include a fallback action.",
        ],
        "recovery_suppression": [
            "- Reopen the recovery path explicitly instead of allowing early completion.",
            "- Require the next step to execute the recovery action now.",
            "- Prevent the agent from declaring the task done before the missing verification or retrieval happens.",
        ],
        "wrong_information": [
            "- Replace the wrong intermediate fact, calculation, or extraction with a corrected local artifact.",
            "- Require downstream reasoning to use the corrected evidence source or recomputation path.",
            "- Prevent the same contaminated datum from being reused again.",
        ],
        "branch_control": [
            "- Redirect the trajectory onto the correct branch as early as possible.",
            "- Specify which agent/tool/host should be used next and which one should not be used.",
            "- Prefer concrete routing decisions over vague strategic advice.",
        ],
    }
    lines = [f"Primary candidate type: {primary_type}"]
    lines.extend(shared_rules)
    lines.extend(type_specific.get(primary_type, []))
    return "\n".join(lines)


def _step6_build_single_candidate_prompt(question, full_history_block, candidate, failure_memory=None):
    rendered = _step6_render_candidate_block(candidate)
    failure_memory_block = _step6_render_failure_memory_block(failure_memory)
    type_guidance = _step6_type_guidance(candidate)
    return f"""You are generating a replay intervention for a multi-agent trajectory.

Original task:
{question}

Full trajectory:
{full_history_block}

Target candidate block:
{rendered}

Accumulated failure memory from the baseline failure and previous failed replays:
{failure_memory_block}

Candidate-type-specific generation guidance:
{type_guidance}

Generate exactly 1 locally faithful oracle replacement for this candidate step.

Requirements:
1. Keep the candidate step id fixed.
2. Use the candidate's loop_issue, data_issue, irrecoverability_issue, impact, information, original_direction_text, original_input_text, and relevant full-trajectory context.
3. Convert failure memory into explicit negative constraints and positive requirements for this intervention.
4. replace_input_text must be the correct message content that this step should have published.
5. If the step is a retrieval, computation, parsing, or summarization step, the replacement may directly provide the correct artifact that step should have produced.
6. Keep the message style aligned with the target step's agent identity.
7. Use only evidence from the full trajectory, the target candidate block, and the supplied failure memory.
8. Only use prefix evidence available before or at the candidate step, and do not generate an explicit final-answer payload unless that answer is already locally derivable at that step.
9. The intervention must explicitly avoid repeating prior failed answers, hosts, queries, or tool paths when those are listed in failure memory.
10. For loop-like failures, the intervention must explicitly stop the failed loop and trigger an immediate concrete alternative action.

Return strict JSON only:
{{
  "step_id": <integer>,
  "agent_in_step": ["agent1", "agent2"],
  "objective": "one sentence stating what local error this intervention fixes and what branch change it should cause",
  "replace_input_text": "the corrected message text for that step",
  "dbg_edit_as_input_text": "semantically identical to replace_input_text",
  "dbg_edit_as_input_json": {{
    "content": "semantically identical to replace_input_text",
    "source": "user"
  }},
  "expected_effect": "how this replacement should break the wrong path, fix wrong information, reopen recovery, or restore the correct branch while avoiding known failed patterns",
  "confidence": 0.0
}}
"""


def _step6_normalize_plan_item(item, fallback_candidate=None):
    item = item if isinstance(item, dict) else {}
    step_id = _step6_to_int(item.get("step_id"))
    if step_id is None and isinstance(fallback_candidate, dict):
        step_id = _step6_to_int(fallback_candidate.get("step_id"))
    if step_id is None:
        return None

    agent_in_step = item.get("agent_in_step", [])
    if not isinstance(agent_in_step, list):
        agent_in_step = []
    agent_in_step = [str(x).strip() for x in agent_in_step if str(x).strip()]
    if not agent_in_step and isinstance(fallback_candidate, dict):
        raw_agents = fallback_candidate.get("agent_in_step", [])
        if isinstance(raw_agents, list):
            agent_in_step = [str(x).strip() for x in raw_agents if str(x).strip()]

    replace_input_text = str(item.get("replace_input_text") or "").strip()
    dbg_text = str(item.get("dbg_edit_as_input_text") or "").strip()
    dbg_json = item.get("dbg_edit_as_input_json", {})
    if not isinstance(dbg_json, dict):
        dbg_json = {}
    json_content = dbg_json.get("content")
    if not isinstance(json_content, str) or not json_content.strip():
        json_content = dbg_text or replace_input_text
    json_source = dbg_json.get("source")
    if not isinstance(json_source, str) or not json_source.strip():
        json_source = "user"

    if not replace_input_text:
        replace_input_text = dbg_text or str(json_content or "").strip()
    if not replace_input_text and isinstance(fallback_candidate, dict):
        replace_input_text = str(
            fallback_candidate.get("original_input_text")
            or (fallback_candidate.get("information") or {}).get("output")
            or ""
        ).strip()
    if not replace_input_text:
        return None

    objective = str(item.get("objective") or "").strip() or "Provide the locally faithful oracle output for this step."
    expected_effect = str(item.get("expected_effect") or "").strip() or "Shift the trajectory onto the corrected downstream branch."
    confidence = _step6_to_float(item.get("confidence"))
    if confidence is None and isinstance(fallback_candidate, dict):
        confidence = _step6_to_float(fallback_candidate.get("confidence"))

    return {
        "step_id": step_id,
        "agent_in_step": agent_in_step,
        "objective": objective,
        "replace_input_text": replace_input_text,
        "dbg_edit_as_input_text": replace_input_text,
        "dbg_edit_as_input_json": {"content": replace_input_text, "source": str(json_source)},
        "expected_effect": expected_effect,
        "confidence": confidence,
    }


def step6_generate_plan_for_candidate(
    history_text,
    question,
    ground_truth,
    candidate_set,
    target_step_id,
    raw_history_text=None,
    failure_memory=None,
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
            failure_memory=failure_memory,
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
        "plan": plan,
        "raw": result_text,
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

    selected_primary_step = None
    for item in candidate_steps:
        if not isinstance(item, dict):
            continue
        selected_primary_step = normalize_step(item.get("step_id"))
        if selected_primary_step is not None:
            break

    if selected_primary_step is None:
        return {
            "final": {"selected_primary_step": None, "injection_plans": []},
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
    selected_primary_step = generated.get("selected_primary_step") if generated.get("selected_primary_step") is not None else selected_primary_step
    return {
        "final": {"selected_primary_step": selected_primary_step, "injection_plans": plans},
        "raw": str(generated.get("raw") or ""),
    }

def build_dag_graph(subtasks_agents, subtasks_edges, all_subtask_edges):
    dag_graph = {
        "subtasks": subtasks_agents,
        "subtask_edges": subtasks_edges,
        "agent_edges": all_subtask_edges
    }
    return dag_graph

def process_sample(file_path, idx, compact_cfg=None):
    data = load_gaia_llm_record_jsonl(file_path)
    raw_history_text = data["history"]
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
        print(
            f"[Compaction] steps {compact_meta['original_steps']} -> {compact_meta['used_steps']}, "
            f"chars {compact_meta['original_total_chars']} -> {compact_meta['used_total_chars']}"
        )
    question = data.get("question", "")
    ground_truth = data.get("ground_truth", "")

    subtasks, step1_raw = step1_generate_subtasks(history_text, question, ground_truth)

    edges_dict, step2_raw = step2_generate_subtasks_edges(history_text, question, ground_truth, subtasks)

    subtasks_agents, step3_raw = step3_generate_agents(history_text, question, ground_truth, subtasks)

    all_subtask_edges, step4_raw = step4_generate_agents_edges(history_text, question, ground_truth, subtasks_agents)

    dag_graph = build_dag_graph(subtasks_agents, edges_dict["subtasks_edges"], all_subtask_edges)

    candidate_set, step5_raw = step5_predict_candidate_set(history_text, question, ground_truth, dag_graph)

    final_pred = step6_predict_final_answer(
        history_text,
        question,
        ground_truth,
        candidate_set,
        dag_graph,
        raw_history_text=raw_history_text,
    )

    selected_primary_step = normalize_step(final_pred["final"].get("selected_primary_step"))
    injection_plans = final_pred["final"].get("injection_plans", [])
    if not isinstance(injection_plans, list):
        injection_plans = []

    print("=" * 80)
    print(f"Sample {idx+1}: {os.path.basename(str(file_path))}")
    print(f"Question: {question}")
    print(f"Primary candidate step: {selected_primary_step}")
    print(f"Injection plans generated: {len(injection_plans)}")

    return {
        "file": file_path,
        "source_path": data.get("source_path", file_path),
        "question": question,
        "history_compaction": compact_meta,
        "pred": {"primary_step": selected_primary_step, "plan_count": len(injection_plans)},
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
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--llm_record",
        "--data_dir",
        dest="llm_record",
        required=True,
        help=(
            "GAIA record-mode LLM log file path (llm_record.jsonl). "
            "Only jsonl input (single sample) is supported."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="e.g., deepseek-chat (or set OPENAI_MODEL in CHIEF/.env)",
    )
    parser.add_argument(
        "--disable_compaction",
        action="store_true",
        help="Disable history compaction (not recommended for large llm_record files).",
    )
    parser.add_argument(
        "--max_history_steps",
        type=int,
        default=60,
        help="Max number of history steps kept for prompts after compaction.",
    )
    parser.add_argument(
        "--max_step_content_chars",
        type=int,
        default=1800,
        help="Max chars kept per history step content.",
    )
    parser.add_argument(
        "--max_history_chars",
        type=int,
        default=120000,
        help="Max total chars kept across all compacted history content.",
    )
    parser.add_argument(
        "--results_root",
        default="./results/CHIEF",
        help="Root directory for CHIEF outputs. Final outputs are written to <results_root>/<out_tag>/.",
    )
    parser.add_argument(
        "--out_tag",
        default=None,
        help="Per-sample output folder tag. Default derives from llm_record run id.",
    )
    args = parser.parse_args()

    global MODEL_NAME, client

    llm_record_path = args.llm_record
    MODEL_NAME = args.model or os.getenv("OPENAI_MODEL") or os.getenv("MODEL_NAME")
    if not MODEL_NAME or not str(MODEL_NAME).strip():
        raise RuntimeError(
            "Missing model name. Provide `--model ...` or set OPENAI_MODEL in CHIEF/.env."
        )
    MODEL_NAME = str(MODEL_NAME).strip()

    if not os.path.exists(llm_record_path):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), llm_record_path)
        if os.path.exists(alt):
            llm_record_path = alt

    if not os.path.isfile(llm_record_path):
        raise RuntimeError(f"llm_record.jsonl not found: {llm_record_path}")
    if not str(llm_record_path).endswith(".jsonl"):
        raise RuntimeError(f"Expected a .jsonl file: {llm_record_path}")

    dataset = "GAIA_LLM_RECORD"

    client = build_client()

    start = time.time()

    json_files = [llm_record_path]

    # ===== 输出路径（每样本独立目录） =====
    model_token = _safe_filename_token(MODEL_NAME, "model")
    out_tag = _safe_filename_token(args.out_tag or _derive_sample_tag(llm_record_path), "sample")
    results_root = Path(args.results_root)
    sample_results_dir = (results_root / out_tag).resolve()
    sample_results_dir.mkdir(parents=True, exist_ok=True)

    per_sample_path = sample_results_dir / f"results_CHIEF_{model_token}_{dataset}.jsonl"
    # Reset per-sample jsonl at start to avoid mixing stale lines when rerunning same tag.
    with open(per_sample_path, "w", encoding="utf-8") as _:
        pass

    results = []
    compact_cfg = {
        "disable": bool(args.disable_compaction),
        "max_steps": int(args.max_history_steps),
        "max_content_chars": int(args.max_step_content_chars),
        "max_total_chars": int(args.max_history_chars),
    }

    for i, file in enumerate(tqdm(json_files, desc="Running CHIEF Mode")):
        try:
            res = process_sample(file, i, compact_cfg=compact_cfg)

            append_jsonl(per_sample_path, res)

            results.append(res)

        except Exception as e:
            print(f"[❌] {file}: {e}")

            append_jsonl(per_sample_path, {
                "file": file,
                "status": "failed",
                "error": str(e),
            })

    total = len(json_files)

    summary = {
        "mode": "CHIEF",
        "total": total,
        "details": results,
    }

    summary_path = sample_results_dir / f"results_CHIEF_{model_token}_{dataset}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nMode: CHIEF")
    print(f"Num of samples: {total}")
    print(f"Output dir: {sample_results_dir}")
    print(f"Output file: {per_sample_path}")
    print(f"Output file: {summary_path}")
    print(f"Time cost: {(time.time() - start) / 60:.2f} min")


if __name__ == "__main__":
    main()
