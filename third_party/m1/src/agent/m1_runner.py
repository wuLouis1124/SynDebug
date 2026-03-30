import asyncio
import json
import os
import re
from datetime import datetime, date
from pathlib import Path
from typing import Any, Dict

from autogen_core.models import SystemMessage, UserMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.teams.magentic_one import MagenticOne
from autogen_agentchat.ui import Console
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor

from data_loader.gaia_dataset import pick_field
from .approval import approval_func

# NEW: debugger hooks
from debugger.hooks import ensure_team_initialized
from debugger.types import AGEPublishMessage
from debugger.llm_cache import LLMRecorder
from debugger.llm_patch import LLMPatchContext, install_llm_patch


def _json_default(o):
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    return str(o)


def dump_result(obj: Any, out_dir: Path, task_id: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path_json = out_dir / f"{task_id}.result.json"
    path_txt = out_dir / f"{task_id}.result.txt"

    if hasattr(obj, "model_dump"):
        payload = obj.model_dump()
    elif hasattr(obj, "dict"):
        payload = obj.dict()
    else:
        payload = {"repr": repr(obj), "str": str(obj)}

    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)

    with open(path_txt, "w", encoding="utf-8") as f:
        f.write(str(obj))

    print(f"Saved: {path_json}")
    print(f"Saved: {path_txt}")


def dump_eval(payload: Dict[str, Any], out_dir: Path, task_id: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path_eval = out_dir / f"{task_id}.eval.json"
    with open(path_eval, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)
    print(f"Saved: {path_eval}")


def _load_llm_inject_spec(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"Failed to load llm inject spec: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"LLM inject spec must be a JSON object: {path}")
    return payload


def _normalize_answer(text: str | None) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "equivalent", "match", "same"}:
            return True
        if lowered in {"false", "no", "0", "not_equivalent", "not match", "different"}:
            return False
    return None


def _candidate_model_info_payloads() -> list[dict[str, Any]]:
    """
    Build tolerant model_info candidates for OpenAI-compatible non-standard model names
    (e.g., DeepSeek model ids) used through OpenAIChatCompletionClient.
    """
    base = {
        "vision": False,
        "function_calling": True,
        "json_output": True,
        "structured_output": True,
    }

    family_candidates: list[Any] = []
    try:
        from autogen_core.models import ModelFamily  # type: ignore

        for attr in ("UNKNOWN", "GPT_4O", "GPT_4", "O1", "R1"):
            if hasattr(ModelFamily, attr):
                family_candidates.append(getattr(ModelFamily, attr))
        try:
            family_candidates.extend(list(ModelFamily))  # type: ignore[arg-type]
        except Exception:
            pass
    except Exception:
        pass

    family_candidates.extend(["unknown", "gpt-4o", "openai"])

    dedup: list[Any] = []
    seen = set()
    for fam in family_candidates:
        key = repr(fam)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(fam)

    payloads: list[dict[str, Any]] = []
    for fam in dedup:
        item = dict(base)
        item["family"] = fam
        payloads.append(item)

    if not payloads:
        payloads = [{**base, "family": "unknown"}]
    return payloads


def _build_chat_client(
    *,
    model_name: str,
    api_key: str,
    base_url: str,
    timeout_s: int,
    max_retries: int,
) -> OpenAIChatCompletionClient:
    client_kwargs = {
        "model": model_name,
        "api_key": api_key,
        "base_url": base_url,
        "timeout": timeout_s,
        "max_retries": max_retries,
        "temperature": 0,
        "top_p": 1,
    }

    try:
        return OpenAIChatCompletionClient(**client_kwargs)
    except ValueError as exc:
        if "model_info is required" not in str(exc).lower():
            raise
        last_exc: Exception = exc
        for model_info in _candidate_model_info_payloads():
            try:
                client = OpenAIChatCompletionClient(**client_kwargs, model_info=model_info)
                print(
                    f"[ModelInfo] Using fallback model_info for non-standard model '{model_name}'. "
                    f"family={model_info.get('family')!r}"
                )
                return client
            except Exception as inner:
                last_exc = inner
        raise last_exc


async def _judge_answer_equivalence_llm(
    *,
    client: OpenAIChatCompletionClient,
    question: str,
    ground_truth: str,
    predicted: str | None,
) -> Dict[str, Any]:
    """
    Use the same LLM configuration as the agent to judge answer equivalence.
    """
    gt_text = str(ground_truth or "").strip()
    predicted_text = "" if predicted is None else str(predicted).strip()
    question_text = str(question or "").strip()

    if not gt_text:
        return {
            "match": None,
            "reason": "ground_truth_empty",
            "raw_response": "",
            "error": "ground_truth_empty",
        }

    system_prompt = (
        "You are a strict answer-equivalence judge. "
        "Decide whether PREDICTED_ANSWER is equivalent to GROUND_TRUTH for the provided QUESTION. "
        "Ignore superficial formatting differences (spaces, punctuation, case) when semantics are identical. "
        "Do not use external knowledge. "
        "Return JSON only."
    )
    user_prompt = (
        "QUESTION:\n"
        f"{question_text}\n\n"
        "GROUND_TRUTH:\n"
        f"{gt_text}\n\n"
        "PREDICTED_ANSWER:\n"
        f"{predicted_text}\n\n"
        "Output JSON only in this schema:\n"
        "{\"equivalent\": true|false, \"reason\": \"short reason\"}"
    )

    try:
        try:
            user_msg = UserMessage(content=user_prompt, source="evaluator")
        except Exception:
            user_msg = UserMessage(content=user_prompt)

        result = await client.create(
            messages=[
                SystemMessage(content=system_prompt),
                user_msg,
            ],
            extra_create_args={"temperature": 0, "top_p": 1},
        )
        raw = result.content if isinstance(result.content, str) else str(result.content)
        raw = raw.strip()

        parsed: Dict[str, Any] | None = None
        try:
            parsed = json.loads(raw)
        except Exception:
            obj_match = re.search(r"\{[\s\S]*\}", raw)
            if obj_match:
                try:
                    parsed = json.loads(obj_match.group(0))
                except Exception:
                    parsed = None

        if not isinstance(parsed, dict):
            return {
                "match": None,
                "reason": "invalid_json_from_judge",
                "raw_response": raw,
                "error": "invalid_json_from_judge",
            }

        match = _coerce_bool(parsed.get("equivalent"))
        reason = str(parsed.get("reason", "")).strip()
        return {
            "match": match,
            "reason": reason,
            "raw_response": raw,
            "error": None,
        }
    except Exception as exc:
        return {
            "match": None,
            "reason": "judge_call_failed",
            "raw_response": "",
            "error": str(exc),
        }


def _extract_final_answer_text(result: Any) -> str | None:
    """Best-effort extraction of final answer text from a TaskResult-like object."""
    messages = getattr(result, "messages", None)
    if isinstance(messages, list):
        for msg in reversed(messages):
            source = getattr(msg, "source", None)
            content = getattr(msg, "content", None)
            if source == "MagenticOneOrchestrator" and isinstance(content, str) and content.strip():
                return content.strip()
        for msg in reversed(messages):
            content = getattr(msg, "content", None)
            if isinstance(content, str) and content.strip():
                return content.strip()

    content = getattr(result, "content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()
    return None


def _extract_final_answer_from_replay_last_output(last_output: str | None) -> str | None:
    """Best-effort extraction of final answer text from replay `last_output`."""
    if last_output is None:
        return None
    text = str(last_output).strip()
    if not text:
        return None

    marker = "content='"
    tail = "', type='"
    start = text.find(marker)
    if start >= 0:
        start += len(marker)
        end = text.find(tail, start)
        if end > start:
            extracted = text[start:end].replace("\\n", "\n").strip()
            if extracted:
                return extracted

    return text


def _unwrap_output_message(msg: Any) -> Any:
    if msg is None:
        return None
    if hasattr(msg, "chat_message"):
        return getattr(msg, "chat_message")
    if hasattr(msg, "message"):
        inner = getattr(msg, "message", None)
        if inner is not None:
            return inner
    resp = getattr(msg, "response", None)
    if resp is not None and hasattr(resp, "chat_message"):
        return getattr(resp, "chat_message")
    return msg


def _render_console_message(msg: Any) -> str:
    name = msg.__class__.__name__
    source = getattr(msg, "source", "unknown")
    if hasattr(msg, "to_text"):
        text = msg.to_text()
    else:
        content = getattr(msg, "content", None)
        text = content if content is not None else str(msg)
    return f"{'-' * 10} {name} ({source}) {'-' * 10}\n{text}"


async def _stream_output_topic(recorder, stop_event: asyncio.Event) -> None:
    """Print output_topic messages as they appear in recorder history."""
    last_idx = 0
    while not stop_event.is_set():
        hist = getattr(recorder, "history", None) or []
        while last_idx < len(hist):
            ev = hist[last_idx]
            last_idx += 1
            try:
                inner = ev.message
                if not isinstance(inner, AGEPublishMessage):
                    continue
                topic_id = getattr(inner, "topic_id", None)
                topic_type = getattr(topic_id, "type", "")
                if isinstance(topic_type, str) and topic_type.startswith("output_topic"):
                    msg = _unwrap_output_message(getattr(inner, "message", None))
                    if msg is None:
                        continue
                    print(_render_console_message(msg))
            except Exception:
                continue
        await asyncio.sleep(0.05)


async def run_m1_once(
    *,
    task: str,
    ex: Dict[str, Any],
    gaia_root: Path,
    out_dir: Path,
    docker_image: str,
    model_name: str,
    base_url: str,
    api_key: str,
    timeout_s: int = 120,
    max_retries: int = 3,
    debugger_recorder=None,
    debugger_replayer=None,
    llm_patch_cfg=None,
) -> Any:
    task_id = pick_field(ex, "task_id", default="idx_unknown")
    ground_truth = pick_field(ex, "Final answer", "final_answer", "answer", "Final Answer", default=None)
    gt_text = str(ground_truth).strip() if ground_truth is not None else ""
    gt_visible = bool(gt_text) and gt_text != "?"

    exec_work_dir = (out_dir / "_executor_workdir").absolute()
    if exec_work_dir.exists() and not exec_work_dir.is_dir():
        # 同名但不是目录（通常是文件），避免 mkdir 直接炸
        exec_work_dir.unlink()
    exec_work_dir.mkdir(parents=True, exist_ok=True)

    extra_volumes = {
        str(gaia_root): {"bind": "/mnt/gaia", "mode": "ro"},
        str(out_dir): {"bind": "/mnt/out", "mode": "rw"},
    }

    client = _build_chat_client(
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
        timeout_s=timeout_s,
        max_retries=max_retries,
    )

    print(f"\n=== Running GAIA sample (M1) ===")
    print(f"TASK_ID={task_id}")
    print(f"Docker mounts: GAIA(ro)->/mnt/gaia, OUT(rw)->/mnt/out\n")

    result: Any = None
    prev_cwd: Path | None = None
    llm_session = None

    def _extract_last_output_text() -> str | None:
        """Best-effort: pull the last message published to output_topic from the recorder."""
        if debugger_recorder is None:
            return None
        hist = getattr(debugger_recorder, "history", None)
        if not hist:
            return None
        for ev in reversed(hist):
            try:
                inner = ev.message
                if not isinstance(inner, AGEPublishMessage):
                    continue
                topic_id = getattr(inner, "topic_id", None)
                topic_type = getattr(topic_id, "type", "")
                if isinstance(topic_type, str) and topic_type.startswith("output_topic"):
                    msg = getattr(inner, "message", None)
                    content = getattr(msg, "content", None)
                    return content if content is not None else str(msg)
            except Exception:
                continue
        return None

    try:
        async with DockerCommandLineCodeExecutor(
            image=docker_image,
            work_dir=str(exec_work_dir),
            extra_volumes=extra_volumes,
            auto_remove=True,
            stop_container=True,
            timeout=timeout_s,
        ) as code_executor:
            prev_cwd = Path.cwd()
            os.chdir(exec_work_dir)
            m1 = MagenticOne(
                client=client,
                approval_func=approval_func,
                code_executor=code_executor,
            )

            # 1) install LLM monkeypatch (LLM-call logs only; runtime replay remains primary)
            if llm_patch_cfg is not None:
                llm_run_dir = Path(llm_patch_cfg.get("run_dir")).absolute()
                tag = llm_patch_cfg.get("tag") or "record"
                patch_mode = str(llm_patch_cfg.get("mode") or "record").strip().lower()
                llm_dir = llm_run_dir / "llm"
                out_path = llm_dir / ("llm_replay.jsonl" if tag == "replay" else "llm_record.jsonl")
                llm_recorder = LLMRecorder(out_path)
                spec_path_raw = llm_patch_cfg.get("inject_spec_path")
                spec_path = Path(spec_path_raw).absolute() if spec_path_raw else None
                inject_spec = _load_llm_inject_spec(spec_path)
                inject_step = inject_spec.get("inject_step_local")
                if not isinstance(inject_step, int) or inject_step <= 0:
                    inject_step = 1
                replace_input_text = str(inject_spec.get("replace_input_text") or "").strip()
                request_injection_enabled = bool(replace_input_text)

                def _runtime_ts():
                    if debugger_recorder is None:
                        return None
                    return debugger_recorder.current_timestamp()
                def _history_len():
                    if debugger_recorder is None:
                        return None
                    return debugger_recorder.history_length()
                llm_ctx = LLMPatchContext(
                    mode=patch_mode,
                    recorder=llm_recorder,
                    replay_source=None,
                    inject_step=(
                        inject_step
                        if patch_mode == "replay" and request_injection_enabled
                        else None
                    ),
                    inject_text=None,
                    inject_replace_input_text=(replace_input_text if patch_mode == "replay" else None),
                    runtime_ts_provider=_runtime_ts,
                    history_len_provider=_history_len,
                    mapping_path=llm_dir / "llm_step_map.jsonl",
                    mismatch_path=llm_dir / "llm_mismatch.jsonl",
                    inject_report_path=llm_dir / "llm_inject_report.jsonl",
                    debug_log_path=llm_dir / "llm_debug.log",
                )
                llm_session = install_llm_patch(client, llm_ctx)
                print(f"[LLM] Patch installed. out={out_path}")

            # 1) 确保 runtime ready（仿 AGDebugger：先注册/初始化 runtime）
            await ensure_team_initialized(m1)

            # 3) attach recorder
            if debugger_recorder is not None:
                if hasattr(debugger_recorder, "set_fs_root"):
                    debugger_recorder.set_fs_root(exec_work_dir)
                debugger_recorder.attach(m1)
                try:
                    print(f"[DBG] Recorder attached. record_dir={debugger_recorder.run_dir}")
                except Exception:
                    print("[DBG] Recorder attached.")

            # 4) replay：load checkpoint + 重发 cutoff 事件，然后跑到 idle
            if debugger_replayer is not None:
                if hasattr(debugger_replayer, "set_fs_root"):
                    debugger_replayer.set_fs_root(exec_work_dir)
                stop_event = asyncio.Event()
                stream_task = None
                if debugger_recorder is not None:
                    stream_task = asyncio.create_task(_stream_output_topic(debugger_recorder, stop_event))

                try:
                    spec = debugger_replayer.prepare()
                    await debugger_replayer.apply(m1, spec)
                    print(f"[DBG] Replay applied. cutoff={spec.cutoff_timestamp}")
                finally:
                    stop_event.set()
                    if stream_task is not None:
                        await stream_task

                last_output = _extract_last_output_text()
                if last_output is not None:
                    print("\n=== Replay last output (output_topic) ===")
                    print(last_output)

                result = {
                    "mode": "replay",
                    "cutoff": spec.cutoff_timestamp,
                    "record_dir": str(debugger_replayer.cfg.record_dir),
                    "last_output": last_output,
                    "num_recorded_events": len(getattr(debugger_recorder, "history", []) or []),
                }
                dump_result(result, out_dir=out_dir, task_id=task_id)
                predicted = _extract_final_answer_from_replay_last_output(last_output)
                exact_match = (
                    _normalize_answer(predicted) == _normalize_answer(gt_text)
                    if gt_visible
                    else None
                )
                llm_judge = (
                    await _judge_answer_equivalence_llm(
                        client=client,
                        question=task,
                        ground_truth=gt_text,
                        predicted=predicted,
                    )
                    if gt_visible
                    else {"match": None, "reason": "ground_truth_hidden", "raw_response": "", "error": None}
                )
                llm_match = llm_judge.get("match")
                final_match = llm_match
                eval_payload = {
                    "mode": "replay",
                    "task_id": task_id,
                    "ground_truth_visible": gt_visible,
                    "ground_truth": gt_text if gt_visible else None,
                    "predicted_final_answer": predicted,
                    "normalized_exact_match": exact_match,
                    "llm_judge_match": llm_match,
                    "evaluation_match": final_match,
                    "evaluation_policy": "llm_judge_only",
                    "llm_judge": llm_judge,
                }
                dump_eval(eval_payload, out_dir=out_dir, task_id=task_id)
                print("\n=== Dev Answer Check ===")
                if gt_visible:
                    print(f"Ground truth: {gt_text}")
                    print(f"Predicted:    {predicted}")
                    print(f"Exact Match:  {exact_match}")
                    print(f"LLM Match:    {llm_match}")
                    print(f"Match:        {final_match}")
                else:
                    print("Ground truth hidden for this split; comparison skipped.")
            else:
                # 正常模式：从头跑
                result = await Console(m1.run_stream(task=task))
                dump_result(result, out_dir=out_dir, task_id=task_id)
                predicted = _extract_final_answer_text(result)
                exact_match = (
                    _normalize_answer(predicted) == _normalize_answer(gt_text)
                    if gt_visible
                    else None
                )
                llm_judge = (
                    await _judge_answer_equivalence_llm(
                        client=client,
                        question=task,
                        ground_truth=gt_text,
                        predicted=predicted,
                    )
                    if gt_visible
                    else {"match": None, "reason": "ground_truth_hidden", "raw_response": "", "error": None}
                )
                llm_match = llm_judge.get("match")
                final_match = llm_match
                eval_payload = {
                    "mode": "record",
                    "task_id": task_id,
                    "ground_truth_visible": gt_visible,
                    "ground_truth": gt_text if gt_visible else None,
                    "predicted_final_answer": predicted,
                    "normalized_exact_match": exact_match,
                    "llm_judge_match": llm_match,
                    "evaluation_match": final_match,
                    "evaluation_policy": "llm_judge_only",
                    "llm_judge": llm_judge,
                }
                dump_eval(eval_payload, out_dir=out_dir, task_id=task_id)
                print("\n=== Dev Answer Check ===")
                if gt_visible:
                    print(f"Ground truth: {gt_text}")
                    print(f"Predicted:    {predicted}")
                    print(f"Exact Match:  {exact_match}")
                    print(f"LLM Match:    {llm_match}")
                    print(f"Match:        {final_match}")
                else:
                    print("Ground truth hidden for this split; comparison skipped.")

            return result

    finally:
        if debugger_recorder is not None:
            try:
                debugger_recorder.finalize()
                try:
                    print(f"[DBG] Recorder finalized. record_dir={debugger_recorder.run_dir}")
                except Exception:
                    print("[DBG] Recorder finalized.")
            except Exception as e:
                print(f"[DBG] Recorder finalize failed: {e}")

        if llm_session is not None:
            try:
                llm_session.restore()
            except Exception:
                pass

        if prev_cwd is not None:
            try:
                os.chdir(prev_cwd)
            except Exception:
                pass

        await client.close()
