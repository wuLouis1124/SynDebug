from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable

BOOTSTRAP_ROOT = Path(__file__).resolve().parents[3]
if str(BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_ROOT))

from syndebug.chief.path_config import ensure_project_sys_paths

ensure_project_sys_paths()

from m1_runtime_debugger.env import configure_warning_filters, load_project_dotenv
from syndebug.chief.chief_adapter import derive_run_artifacts, load_chief_result, run_chief_analysis
from syndebug.chief.chief_mapping import map_plan_to_runtime
from syndebug.chief.chief_failure_memory import summarize_failure_memory
from syndebug.chief.chief_prompt_builder import build_replay_suggestion
from syndebug.chief.chief_step6_planner import ensure_step6_plan_for_step
from syndebug.chief.chief_trial_compatible_builder import build_trial_compatible
import scripts.m1_replay_intervener as replay_api

load_project_dotenv()
configure_warning_filters()


def _truthy_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _should_save_replay_pickles() -> bool:
    return _truthy_env("CHIEF_SAVE_REPLAY_PICKLES", False)


def _artifact_prefix(history_pickle: Path) -> str:
    stem = history_pickle.stem
    return stem[:-8] if stem.endswith("_history") else stem


def _select_candidate_step(chief_result: Dict[str, Any], plan_index: int) -> int:
    candidates = ((chief_result.get("step5") or {}).get("candidate_error_steps") or [])
    ranked_steps = [
        int(candidate.get("step_id"))
        for candidate in candidates
        if isinstance(candidate, dict) and isinstance(candidate.get("step_id"), int)
    ]
    if not ranked_steps:
        raise RuntimeError("CHIEF result does not contain step5 candidate_error_steps")
    if plan_index < 0 or plan_index >= len(ranked_steps):
        raise IndexError(f"plan_index out of range: {plan_index}, total_candidates={len(ranked_steps)}")
    return ranked_steps[plan_index]


def _is_orchestrator(name: Any) -> bool:
    return isinstance(name, str) and "orchestrator" in name.lower()


def _resolve_target_step(steps: list[dict[str, Any]], suggestion: Dict[str, Any]) -> dict[str, Any]:
    requested_idx = int(suggestion.get("step"))
    if not (0 <= requested_idx < len(steps)):
        raise RuntimeError(f"Mapped runtime step out of range: {requested_idx} / {len(steps)}")
    return steps[requested_idx]


def _build_edited_message(step: Dict[str, Any], suggestion: Dict[str, Any]) -> tuple[int, Dict[str, Any], Any]:
    ts = step.get("timestamp")
    if ts is None:
        raise RuntimeError("Target step missing timestamp")

    orig_msg = step.get("message") or {}
    orig_chat = (orig_msg.get("response", {}) or {}).get("chat_message", {})
    orig_type = orig_chat.get("type", "TextMessage")
    orig_content = orig_chat.get("content")

    new_content = replay_api.build_new_content(orig_type, suggestion, orig_content)
    chat_message = {
        **{k: v for k, v in orig_chat.items() if k != "content"},
        "id": orig_chat.get("id"),
        "created_at": orig_chat.get("created_at"),
        "content": new_content,
        "type": orig_type,
    }
    edited_message = {
        **{k: v for k, v in orig_msg.items() if k != "response"},
        "response": {
            "chat_message": chat_message,
            "inner_messages": (orig_msg.get("response", {}) or {}).get("inner_messages"),
        },
    }
    return int(ts), edited_message, new_content


def _apply_edit_with_fallback(ts: int, edited_message: Dict[str, Any], new_content: Any, target_step: Dict[str, Any]) -> None:
    replay_api.http_post_json("/editAndRevertHistoryMessage", {"timestamp": ts, "body": edited_message})
    if replay_api.verify_edit_applied(ts, new_content):
        return

    try:
        queue = replay_api.http_get_json("/getMessageQueue") or []
        target_q = None
        target_name = edited_message.get("name") or (((target_step.get("message") or {}).get("response", {}) or {}).get("chat_message", {}) or {}).get("source")
        original_content = (((target_step.get("message") or {}).get("response", {}) or {}).get("chat_message", {}) or {}).get("content")
        for idx, qmsg in enumerate(queue):
            if not isinstance(qmsg, dict):
                continue
            if qmsg.get("type") != edited_message.get("type"):
                continue
            if qmsg.get("name") != target_name:
                continue
            qchat = (qmsg.get("response", {}) or {}).get("chat_message", {})
            if json.dumps(qchat.get("content"), sort_keys=True, ensure_ascii=False) == json.dumps(original_content, sort_keys=True, ensure_ascii=False):
                target_q = idx
                break
        if target_q is not None:
            replay_api.http_post_json("/editQueue", {"idx": target_q, "body": edited_message})
    except Exception:
        pass


def _save_replay_artifacts(
    output_dir: Path,
    artifact_prefix: str,
    *,
    save_pickles: bool | None = None,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    hist_pkl = output_dir / f"{artifact_prefix}_history.pickle"
    cache_pkl = output_dir / f"{artifact_prefix}_cache.pickle"
    logs_json = output_dir / f"{artifact_prefix}_logs.json"
    sess_json = output_dir / f"{artifact_prefix}_history.json"
    if save_pickles is None:
        save_pickles = _should_save_replay_pickles()

    if save_pickles:
        try:
            replay_api.http_post_json("/save_to_file_custom", {"history_path": str(hist_pkl), "cache_path": str(cache_pkl)})
        except Exception:
            replay_api.http_post_json(f"/save_to_file_custom?history={hist_pkl}&cache={cache_pkl}")

    try:
        logs = replay_api.http_get_json("/logs")
        logs_json.write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    try:
        session = replay_api.http_get_json("/getSessionHistory")
        sess_json.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

    return {
        "history_pickle": str(hist_pkl) if save_pickles else "",
        "cache_pickle": str(cache_pkl) if save_pickles else "",
        "logs_json": str(logs_json),
        "history_json": str(sess_json),
        "replay_pickles_saved": save_pickles,
    }


def _iter_session_entries(session: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    history_root = session.get("history")
    if isinstance(history_root, dict):
        sessions = history_root.get("sessions")
        if isinstance(sessions, list):
            for sess in sessions:
                if not isinstance(sess, dict):
                    continue
                entries = sess.get("history")
                if isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, dict):
                            yield entry
            return
        entries = history_root.get("history")
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict):
                    yield entry
            return
    if isinstance(history_root, list):
        for entry in history_root:
            if isinstance(entry, dict):
                yield entry


def _find_groupchat_termination(session: Dict[str, Any]) -> Dict[str, Any] | None:
    for entry in reversed(list(_iter_session_entries(session))):
        message = entry.get("message")
        if isinstance(message, dict) and message.get("type") == "GroupChatTermination":
            return message
    return None


def _extract_runtime_error(logs: Any) -> str | None:
    if not isinstance(logs, list):
        return None
    error_markers = ("Traceback", "Error processing publish message", "BadRequestError", "Web surfing error:")
    for entry in reversed(logs):
        if not isinstance(entry, dict):
            continue
        message = entry.get("message")
        text = message if isinstance(message, str) else json.dumps(message, ensure_ascii=False)
        if entry.get("level") == "ERROR":
            return text[:2000]
        if any(marker in text for marker in error_markers):
            return text[:2000]
    return None


def _summarize_replay_outcome(*, terminated: bool, session: Dict[str, Any], logs: Any) -> Dict[str, Any]:
    termination = _find_groupchat_termination(session)
    termination_error = None
    termination_message = None
    if isinstance(termination, dict):
        termination_error = termination.get("error")
        stop_message = termination.get("message")
        if isinstance(stop_message, dict):
            termination_message = stop_message.get("content")

    runtime_error = _extract_runtime_error(logs)
    if termination_error:
        status = "terminated_with_error"
    elif terminated:
        status = "ok"
    elif runtime_error:
        status = "runtime_error"
    else:
        status = "timeout"

    return {
        "status": status,
        "termination_error": termination_error,
        "termination_message": termination_message,
        "runtime_error": runtime_error,
    }


def run_static_replay(
    *,
    artifacts: Dict[str, Path],
    suggestion: Dict[str, Any],
    output_dir: Path,
    port: int,
    model: str | None,
    save_pickles: bool | None = None,
) -> Dict[str, Any]:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    env["M1_SESSION_OUT_DIR"] = str(output_dir)
    env["AGDEBUGGER_UVICORN_ACCESS_LOG"] = "false"
    env["AGDEBUGGER_UVICORN_LOG_LEVEL"] = "warning"
    env["M1_CODE_EXECUTOR"] = "local"
    if model:
        env["M1_MODEL"] = model

    proc = subprocess.Popen(
        [
            sys.executable,
            str(ASE_ROOT / "scripts" / "m1_state_loader.py"),
            "--history",
            str(artifacts["history_pickle"]),
            "--cache",
            str(artifacts["cache_pickle"]),
            "--port",
            str(port),
        ],
        cwd=str(ASE_ROOT),
        env=env,
    )

    try:
        replay_api.BASE_URL = f"http://127.0.0.1:{port}/api"
        if not replay_api.wait_server(90):
            raise RuntimeError("Restored backend not reachable")

        session = replay_api.http_get_json("/getSessionHistory")
        steps = replay_api.get_groupchat_steps(session)
        if not steps:
            raise RuntimeError("No GroupChatAgentResponse steps found after restore")

        target_step = _resolve_target_step(steps, suggestion)
        ts, edited_message, new_content = _build_edited_message(target_step, suggestion)
        _apply_edit_with_fallback(ts, edited_message, new_content, target_step)

        baseline_cnt = replay_api._get_session_message_count()
        replay_api.http_post_json("/start_loop")
        replay_api._wait_for_message_count_increase(baseline_cnt, timeout=600.0, poll=2.0)
        terminated = replay_api.wait_until_terminated(max_wait_sec=900)
        if not terminated:
            replay_api.wait_until_idle(poll=2.0, stable=2, max_wait=900)

        try:
            logs = replay_api.http_get_json("/logs")
        except Exception:
            logs = None
        try:
            session = replay_api.http_get_json("/getSessionHistory")
        except Exception:
            session = {}

        outcome = _summarize_replay_outcome(terminated=terminated, session=session, logs=logs)
        saved = _save_replay_artifacts(
            output_dir,
            _artifact_prefix(artifacts["history_pickle"]) + "_chief_replay",
            save_pickles=save_pickles,
        )
        return {
            "edited_timestamp": ts,
            "edited_groupchat_step": target_step.get("groupchat_step_index"),
            "terminated": terminated,
            "output_dir": str(output_dir),
            **outcome,
            **saved,
        }
    finally:
        try:
            proc.terminate()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SynDebug static replay validation on a recorded M1 run")
    parser.add_argument("--run-dir", required=True, help="Recorded run directory, e.g. logs/gaia/gaia_l3_i0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--model", default=None, help="Model for restored replay run (defaults to M1_MODEL/OPENAI_MODEL)")
    parser.add_argument("--chief-model", default=None, help="Model passed to CHIEF analyzer")
    parser.add_argument("--semantic-model", default=None, help="Deprecated; Stage 2 no longer uses a separate semantic generation model")
    parser.add_argument("--intervention-model", default=None, help="Deprecated for replay suggestion generation; Step 6 model is read from CHIEF_STEP6_MODEL in .env")
    parser.add_argument("--plan-index", type=int, default=0)
    parser.add_argument("--chief-results-jsonl", default=None, help="Reuse an existing CHIEF results jsonl instead of invoking CHIEF")
    parser.add_argument("--reuse-chief-output", action="store_true", help="Reuse existing CHIEF output under <run-dir>/chief if present")
    parser.add_argument("--output-dir", default=None, help="Directory for static replay outputs; defaults to <run-dir>/chief_replay/plan_<idx>")
    args = parser.parse_args()

    artifacts = derive_run_artifacts(args.run_dir)
    run_dir = Path(args.run_dir).resolve()

    if args.chief_results_jsonl:
        chief_result_row = load_chief_result(args.chief_results_jsonl)
        chief_jsonl_path = Path(args.chief_results_jsonl).resolve()
        chief_results_dir = chief_jsonl_path.parent
        runtime_history_path = Path(
            chief_result_row.get("source_path")
            or (chief_results_dir / "_inputs" / "runtime_semantic_history.json")
        ).resolve()
    else:
        chief_run = run_chief_analysis(
            artifacts["history_json"],
            model=args.chief_model,
            results_dir=run_dir / "chief",
            out_tag=run_dir.name,
            reuse_existing=args.reuse_chief_output,
        )
        chief_result_row = chief_run["result"]
        chief_jsonl_path = Path(chief_run["result_jsonl"]).resolve()
        chief_results_dir = Path(chief_run["results_dir"]).resolve()
        runtime_history_path = Path(chief_run["runtime_history"]).resolve()

    target_step_id = _select_candidate_step(chief_result_row, args.plan_index)
    baseline_semantic_payload = _load_json(runtime_history_path)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else (run_dir / "chief_replay" / f"plan_{args.plan_index}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    failure_memory = summarize_failure_memory(
        run_label=run_dir.name,
        run_dir=run_dir,
        baseline_history_json_path=artifacts["history_json"],
        baseline_semantic_payload=baseline_semantic_payload,
        output_root=output_dir.parent,
        question=str(chief_result_row.get("question") or baseline_semantic_payload.get("question") or ""),
        ground_truth=str(chief_result_row.get("ground_truth") or baseline_semantic_payload.get("ground_truth") or ""),
    )
    chief_plan = ensure_step6_plan_for_step(
        chief_result=chief_result_row,
        step_id=target_step_id,
        source_history_path=runtime_history_path,
        model=args.chief_model,
        failure_memory=failure_memory,
    )["plan"]
    mapped_plan = map_plan_to_runtime(
        plan=chief_plan,
        llm_step_map_path=artifacts["llm_step_map"],
        history_json_path=artifacts["history_json"],
        runtime_history_path=runtime_history_path,
    )
    trial_compatible = build_trial_compatible(
        chief_result=chief_result_row,
        mapped_plan=mapped_plan,
        history_json_path=artifacts["history_json"],
        plan_index=args.plan_index,
    )
    suggestion = build_replay_suggestion(
        chief_plan=chief_plan,
        trial_compatible=trial_compatible,
        mapped_plan=mapped_plan,
    )

    (output_dir / "chief_result_row.json").write_text(json.dumps(chief_result_row, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "failure_memory.json").write_text(json.dumps(failure_memory, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "chief_plan.json").write_text(json.dumps(chief_plan, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "mapped_plan.json").write_text(json.dumps(mapped_plan, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "trial_compatible.json").write_text(json.dumps(trial_compatible, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "replay_suggestion.json").write_text(json.dumps(suggestion, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        replay_result = run_static_replay(
            artifacts=artifacts,
            suggestion=suggestion,
            output_dir=output_dir,
            port=args.port,
            model=args.model or os.getenv("M1_MODEL") or os.getenv("OPENAI_MODEL"),
        )
    except Exception as exc:
        replay_result = {
            "status": "launch_error",
            "terminated": False,
            "termination_error": None,
            "termination_message": None,
            "runtime_error": f"{type(exc).__name__}: {exc}",
            "edited_timestamp": None,
            "edited_groupchat_step": None,
            "output_dir": str(output_dir),
        }
    replay_result.update(
        {
            "run_dir": str(run_dir),
            "chief_results_jsonl": str(chief_jsonl_path),
            "chief_results_dir": str(chief_results_dir),
            "plan_index": args.plan_index,
            "chief_step_id": chief_plan.get("step_id"),
            "runtime_timestamp": mapped_plan.get("runtime_timestamp"),
        }
    )
    (output_dir / "replay_result.json").write_text(json.dumps(replay_result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(replay_result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


