from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

_ORCHESTRATOR_TOKEN = "orchestrator"
_NON_ANSWER_MARKERS = (
    "we are working to address the following user request:",
    "to answer this request we have assembled the following team:",
    "here is an initial fact sheet to consider:",
    "here is the plan to follow as best as possible:",
)


def _normalize_text(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = text.replace("；", ";").replace("，", ",")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*([;,])\s*", r"\1", text)
    return text.casefold().strip()


def _parse_numeric(value: str) -> Optional[float]:
    text = _normalize_text(value).replace(",", "")
    if not text:
        return None
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text):
        try:
            return float(text)
        except Exception:
            return None
    return None


def _candidate_prediction_variants(value: str) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    candidates = [text]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        candidates.append(lines[-1])
    patterns = [
        r"final answer(?: is|:)?\s*[\"'`]?([^\"'`\n\.]+)[\"'`]?",
        r"result(?: is|:)?\s*[\"'`]?([^\"'`\n\.]+)[\"'`]?",
        r"answer(?: is|:)?\s*[\"'`]?([^\"'`\n\.]+)[\"'`]?",
    ]
    lowered = text.lower()
    for pattern in patterns:
        match = re.search(pattern, lowered, flags=re.IGNORECASE)
        if match:
            start, end = match.span(1)
            candidates.append(text[start:end].strip(" \t\r\n\"'`.,;:"))
    for quoted in re.findall(r"[\"'`]([^\"'`\n]{1,200})[\"'`]", text):
        candidates.append(quoted.strip())

    out: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        normalized = _normalize_text(item)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        out.append(item.strip())
    return out


def _resolve_local_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    raw = str(path)
    if os.name == "nt":
        match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", raw)
        if match:
            converted = Path(f"{match.group(1).upper()}:/{match.group(2)}")
            if converted.exists():
                return converted
    return candidate


def _session_entries_in_priority_order(payload: Dict[str, Any]) -> Iterable[list[Dict[str, Any]]]:
    histories = payload.get("message_history")
    if not isinstance(histories, dict):
        return []

    current_session = str(payload.get("current_session")) if payload.get("current_session") is not None else None
    ordered_keys = []
    if current_session and current_session in histories:
        ordered_keys.append(current_session)

    def _sort_key(key: str) -> tuple[int, int | str]:
        try:
            return (0, int(key))
        except Exception:
            return (1, key)

    for key in sorted(histories.keys(), key=_sort_key, reverse=True):
        if key not in ordered_keys:
            ordered_keys.append(key)

    for key in ordered_keys:
        session = histories.get(key)
        if not isinstance(session, dict):
            continue
        entries = session.get("messages") or session.get("history")
        if not isinstance(entries, list):
            continue
        filtered = [entry for entry in entries if isinstance(entry, dict)]
        if filtered:
            yield filtered


def _extract_chat_message(entry: Dict[str, Any]) -> Dict[str, Any] | None:
    message = entry.get("message")
    if not isinstance(message, dict):
        return None
    msg_type = message.get("type")
    if msg_type == "GroupChatMessage":
        inner = message.get("message")
        return inner if isinstance(inner, dict) else None
    if msg_type == "GroupChatAgentResponse":
        response = message.get("response")
        if isinstance(response, dict):
            inner = response.get("chat_message")
            return inner if isinstance(inner, dict) else None
    if msg_type == "GroupChatTermination":
        inner = message.get("message")
        return inner if isinstance(inner, dict) else None
    return None


def extract_final_answer_from_history_json(history_json_path: str | Path) -> str:
    path = _resolve_local_path(history_json_path)
    if not path.exists():
        return ""
    payload = json.loads(path.read_text(encoding="utf-8"))
    for entries in _session_entries_in_priority_order(payload):
        for entry in reversed(entries):
            chat_message = _extract_chat_message(entry)
            if not isinstance(chat_message, dict):
                continue
            source = str(chat_message.get("source") or chat_message.get("name") or "")
            if _ORCHESTRATOR_TOKEN not in source.lower():
                continue
            content = chat_message.get("content")
            if isinstance(content, str) and content.strip():
                text = content.strip()
                normalized = _normalize_text(text)
                if any(marker in normalized for marker in _NON_ANSWER_MARKERS):
                    continue
                return text
    return ""


def resolve_ground_truth_for_run(run_label: str, run_dir: str | Path | None = None) -> str:
    candidates: list[Path] = []
    if run_dir is not None:
        run_dir_path = Path(run_dir).resolve()
        candidates.append(run_dir_path / "session_metadata.json")
        candidates.append(run_dir_path / "record" / "session_metadata.json")

    for path in candidates:
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        value = payload.get("ground_truth")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def judge_answer_semantic_equivalence(
    *,
    ground_truth: str,
    predicted_answer: str,
    model: str | None = None,
) -> Dict[str, Any]:
    from syndebug.chief.llm_utils import chat_once_json_detailed, make_openai_client

    resolved_model = (
        model
        or os.getenv("CHIEF_ANSWER_JUDGE_MODEL")
        or os.getenv("CHIEF_DYNAMIC_RERANK_MODEL")
        or os.getenv("CHIEF_STEP6_MODEL")
        or os.getenv("CHIEF_MODEL")
        or os.getenv("OPENAI_MODEL")
    )
    if not resolved_model:
        return {"enabled": False, "equivalent": False, "reason": "judge_model_missing"}

    prompt = f"""Determine whether the predicted final answer is semantically equivalent to the ground truth for a GAIA task.

Ground truth:
{ground_truth}

Predicted answer:
{predicted_answer}

Rules:
- Ignore trivial formatting differences.
- Accept semantically identical surface forms.
- Do not accept answers that add unsupported extra content.
- Return strict JSON only.

Expected JSON:
{{
  "equivalent": true,
  "reason": "short explanation"
}}"""

    client = make_openai_client()
    raw = chat_once_json_detailed(
        client=client,
        model=resolved_model,
        messages=[
            {"role": "system", "content": "You are a strict answer equivalence judge. Return JSON only."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=300,
    )
    parsed = raw.get("parsed")
    equivalent = bool(isinstance(parsed, dict) and parsed.get("equivalent") is True)
    return {
        "enabled": True,
        "model": resolved_model,
        "equivalent": equivalent,
        "reason": str((parsed or {}).get("reason") or ""),
        "raw_text": raw.get("text") or "",
        "parse_error": raw.get("parse_error") or "",
    }


def compare_answers(
    *,
    ground_truth: str,
    predicted_answer: str,
    judge_model: str | None = None,
    enable_llm_judge: bool = True,
) -> Dict[str, Any]:
    gt = str(ground_truth or "").strip()
    pred = str(predicted_answer or "").strip()
    if not gt or not pred:
        return {
            "answer_correct": False,
            "match_method": "missing_value",
            "judge": None,
        }

    gt_norm = _normalize_text(gt)
    gt_num = _parse_numeric(gt)
    for variant in _candidate_prediction_variants(pred):
        pred_norm = _normalize_text(variant)
        if gt_norm == pred_norm:
            return {
                "answer_correct": True,
                "match_method": "normalized_exact",
                "matched_variant": variant,
                "judge": None,
            }
        pred_num = _parse_numeric(variant)
        if gt_num is not None and pred_num is not None and math.isclose(gt_num, pred_num, rel_tol=1e-9, abs_tol=1e-9):
            return {
                "answer_correct": True,
                "match_method": "numeric_exact",
                "matched_variant": variant,
                "judge": None,
            }

    if enable_llm_judge:
        judge = judge_answer_semantic_equivalence(
            ground_truth=gt,
            predicted_answer=pred,
            model=judge_model,
        )
        if judge.get("enabled") and judge.get("equivalent") is True:
            return {
                "answer_correct": True,
                "match_method": "llm_judge",
                "judge": judge,
            }
        return {
            "answer_correct": False,
            "match_method": "llm_judge_no_match" if judge.get("enabled") else "judge_unavailable",
            "judge": judge,
        }

    return {
        "answer_correct": False,
        "match_method": "heuristic_no_match",
        "judge": None,
    }


def evaluate_history_answer(
    *,
    history_json_path: str | Path,
    run_label: str,
    run_dir: str | Path | None = None,
    judge_model: str | None = None,
    enable_llm_judge: bool = True,
) -> Dict[str, Any]:
    final_answer = extract_final_answer_from_history_json(history_json_path)
    ground_truth = resolve_ground_truth_for_run(run_label, run_dir=run_dir)
    comparison = compare_answers(
        ground_truth=ground_truth,
        predicted_answer=final_answer,
        judge_model=judge_model,
        enable_llm_judge=enable_llm_judge,
    )
    return {
        "final_answer": final_answer,
        "ground_truth": ground_truth,
        **comparison,
    }
