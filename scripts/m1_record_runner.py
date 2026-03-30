#!/usr/bin/env python3
"""
Simulation Runner for agdebugger

Launches agdebugger and automatically sends a scenario task.
Runs continuously like the original agdebugger command until manually stopped.

Usage:
  python scripts/m1_record_runner.py --scenario 1 --port 8081
"""

import argparse
import os
import inspect
import json
import sys
import time
import threading
import logging
import signal
import subprocess
from pathlib import Path
from urllib.request import urlopen, Request

# 馃攪 DISABLE VERBOSE LOGS: Suppress uvicorn and other access logs
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
logging.getLogger("uvicorn").setLevel(logging.WARNING)
logging.getLogger("uvicorn.error").setLevel(logging.WARNING)
logging.getLogger("fastapi").setLevel(logging.WARNING)

# Auto-detect project root
PROJECT_ROOT = Path(__file__).parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
AGDEBUGGER_SRC = PROJECT_ROOT / "src" / "agdebugger" / "src"
sys.path.insert(0, str(PROJECT_ROOT))  # Add project root to path
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(AGDEBUGGER_SRC))

from m1_runtime_debugger.env import configure_warning_filters, env_get, gaia_run_dir, gaia_websurfer_profile_dir, load_project_dotenv
from m1_runtime_debugger.gaia_loader import load_gaia_task
from scripts.websurfer_env import build_playwright_proxy_settings, default_search_engine, ignore_https_errors

load_project_dotenv()
configure_warning_filters()

# Optional handcrafted scenario inputs kept separate from benchmark datasets.
SCENARIO_DIR = PROJECT_ROOT / "datasets" / "scenarios" / "handcrafted"
BASE_URL = "http://127.0.0.1:8081/api"  # Default, will be updated in main()
# Batch controls
RUN_DIR: Path | None = None
RUN_LABEL: str | None = None
AUTO_EXIT: bool = False


def _safe_filesurfer_cwd(base_path: str | None) -> str:
    target = str(base_path or PROJECT_ROOT)
    try:
        os.getcwd()
    except FileNotFoundError:
        try:
            os.chdir(target)
        except Exception:
            os.chdir(str(PROJECT_ROOT))
    return target


def load_scenario_task(scenario_id: str, task_source: str = "content") -> str:
    """Load task from scenario JSON file.

    task_source:
      - "content" (default): use the first human message's content in `history`
      - "question": use top-level `question`/`task`/`query`
    """
    scenario_file = SCENARIO_DIR / f"{scenario_id}.json"
    if not scenario_file.exists():
        raise FileNotFoundError(f"Scenario file not found: {scenario_file}")

    with scenario_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if (task_source or "").lower() == "content":
        hist = data.get("history")
        if isinstance(hist, list) and len(hist) > 0:
            for item in hist:
                if isinstance(item, dict) and item.get("step_idx") == 0 and item.get("content"):
                    return item["content"]

    task = data.get("question") or data.get("task") or data.get("query")
    if not task:
        raise ValueError(f"No task found in scenario file: {scenario_file}")
    return task



def load_task_spec(args) -> tuple[str, str, dict]:
    dataset = str(args.dataset or "scenario").strip().lower()
    if dataset == "gaia":
        task, run_label, meta = load_gaia_task(
            gaia_root=args.gaia_root,
            year=str(args.year),
            split_name=str(args.split),
            index=int(args.index),
            level=int(args.level),
        )
        return task, run_label, meta

    task = load_scenario_task(args.scenario, args.task_source)
    return task, f"scenario_{args.scenario}", {"dataset": "scenario", "scenario": args.scenario}


def send_task_when_ready(task: str, max_wait: int = 60):
    """Wait for backend and send task as a single GroupChatStart to orchestrator."""
    print(f"[runner] Will send task: {task[:80]}...")

    start_time = time.time()
    while time.time() - start_time < max_wait:
        try:
            with urlopen(Request(f"{BASE_URL}/loop_status"), timeout=3) as resp:
                resp.read()

            with urlopen(Request(f"{BASE_URL}/agents"), timeout=5) as resp:
                agents = json.loads(resp.read().decode("utf-8"))
            if not agents:
                time.sleep(1)
                continue
            orchestrator = next((name for name in agents if "orchestrator" in name.lower()), agents[0])
            print(f"[runner] Backend ready, sending GroupChatStart to: {orchestrator}")
            time.sleep(1)

            text_msg = {"source": "user", "content": task, "type": "TextMessage"}
            gcs_body = {"messages": [text_msg], "type": "GroupChatStart"}
            payload = {"type": "GroupChatStart", "recipient": orchestrator, "body": gcs_body}
            data = json.dumps(payload).encode("utf-8")
            with urlopen(Request(f"{BASE_URL}/send", data=data, headers={"Content-Type": "application/json"}, method="POST"), timeout=10) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            print(f"[runner] GroupChatStart sent: {result}")

            with urlopen(Request(f"{BASE_URL}/start_loop", data=b'{}', headers={"Content-Type": "application/json"}, method="POST"), timeout=10) as resp:
                loop_result = json.loads(resp.read().decode("utf-8"))
            print(f"[runner] Processing started: {loop_result}")
            return
        except Exception:
            time.sleep(2)

    print("[runner] Backend not ready within timeout, task not sent")


# --- Minimal helpers for waiting and saving (run from scripts/ dir) ---

def _http_get_json(path: str):
    with urlopen(Request(f"{BASE_URL}{path}"), timeout=10) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _http_post_json(path: str, payload: dict | None = None):
    data = (json.dumps(payload or {})).encode("utf-8")
    with urlopen(Request(f"{BASE_URL}{path}", data=data, headers={"Content-Type": "application/json"}, method="POST"), timeout=15) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _get_session_message_count() -> int:
    """Return the number of messages in the current session history (best-effort)."""
    try:
        sess = _http_get_json("/getSessionHistory")
        cur = sess.get("current_session")
        mh = sess.get("message_history", {})
        if cur is None or str(cur) not in mh:
            # Some servers use int keys; handle both
            if isinstance(cur, int) and cur in mh:
                return len(mh[cur].get("messages", []))
            return 0
        return len(mh[str(cur)].get("messages", [])) if isinstance(mh, dict) else 0
    except Exception:
        return 0


def _get_logs_count() -> int:
    """Return number of log entries (best-effort)."""
    try:
        logs = _http_get_json("/logs")
        return len(logs) if isinstance(logs, list) else 0
    except Exception:
        return 0


def _has_groupchat_termination() -> bool:
    """Return True if any relevant session contains a GroupChatTermination event."""
    try:
        payload = _http_get_json("/getSessionHistory")
        message_history = payload.get("message_history", {})

        def _resolve_messages(session_id: object) -> list[dict]:
            if not isinstance(message_history, dict):
                return []
            for key in (session_id, str(session_id) if session_id is not None else None):
                if key is None:
                    continue
                session = message_history.get(key)
                if isinstance(session, dict):
                    messages = session.get("messages")
                    if isinstance(messages, list):
                        return messages
            return []

        candidates: list[object] = []
        seen: set[str] = set()

        def _append_candidate(candidate: object) -> None:
            if candidate is None:
                return
            key = str(candidate)
            if key in seen:
                return
            seen.add(key)
            candidates.append(candidate)

        _append_candidate(payload.get("actual_session"))
        _append_candidate(payload.get("current_session"))

        if isinstance(message_history, dict) and message_history:
            try:
                last_key = max(
                    message_history.keys(),
                    key=lambda k: (0, int(k)) if str(k).isdigit() else (1, str(k)),
                )
            except Exception:
                last_key = next(iter(message_history.keys()))
            _append_candidate(last_key)
            for key in message_history.keys():
                _append_candidate(key)

        for candidate in candidates:
            messages = _resolve_messages(candidate)
            for item in reversed(messages):
                msg = item.get("message", {}) if isinstance(item, dict) else {}
                if msg.get("type") == "GroupChatTermination":
                    return True
        return False
    except Exception:
        return False


def wait_until_terminated(poll_interval: float = 1.0, max_wait_sec: int = 1800) -> bool:
    """Poll session history for GroupChatTermination; return True when observed, else False on timeout."""
    print("[runner] Waiting for GroupChatTermination event...")
    start = time.time()
    stable_without_termination = 0
    last_snapshot = None
    while time.time() - start < max_wait_sec:
        if _has_groupchat_termination():
            print("[runner] Detected GroupChatTermination")
            return True
        try:
            loop_status = _http_get_json("/loop_status")
            num = _http_get_json("/num_tasks")
            queue = _http_get_json("/getMessageQueue")
            snapshot = {
                "processing": bool(loop_status),
                "num": int(num.get("value", 0) if isinstance(num, dict) else (num or 0)),
                "qlen": len(queue) if isinstance(queue, list) else int(queue or 0),
                "messages": _get_session_message_count(),
                "logs": _get_logs_count(),
            }
            if snapshot == last_snapshot and snapshot["messages"] > 0 and not snapshot["processing"] and snapshot["num"] == 0 and snapshot["qlen"] == 0:
                stable_without_termination += 1
                if stable_without_termination >= 5:
                    print("[runner] Backend became idle without GroupChatTermination; saving partial artifacts")
                    return False
            else:
                stable_without_termination = 0
                last_snapshot = snapshot
        except Exception:
            pass
        time.sleep(poll_interval)
    print("[runner] Timeout while waiting for termination event")
    return False


def wait_until_idle(poll_interval: float = 2.0, stable_checks: int = 2, max_wait_sec: int = 600) -> bool:
    """Wait until the backend finishes processing."""
    print("[runner] Waiting for processing to complete...")
    start = time.time()
    stable = 0
    last_snapshot = None

    while time.time() - start < max_wait_sec:
        try:
            loop_status = _http_get_json("/loop_status")
            num = _http_get_json("/num_tasks")
            queue = _http_get_json("/getMessageQueue")

            if isinstance(num, dict):
                num = num.get("value", 0)
            try:
                qlen = len(queue) if isinstance(queue, list) else int(queue or 0)
            except Exception:
                qlen = 0
            try:
                processing = bool(loop_status)
            except Exception:
                processing = False

            snapshot = {"processing": processing, "num": int(num), "qlen": int(qlen)}
            if snapshot != last_snapshot:
                print(f"[runner] Status => processing={snapshot['processing']} num_tasks={snapshot['num']} queue_len={snapshot['qlen']}")
                last_snapshot = snapshot

            if snapshot["num"] == 0 and snapshot["qlen"] == 0:
                stable += 1
                if stable >= stable_checks:
                    print("[runner] Detected idle state (num_tasks=0, queue_len=0). Stopping loop...")
                    try:
                        if bool(_http_get_json("/loop_status")):
                            _http_post_json("/stop_loop")
                    except Exception:
                        pass
                    end_wait = time.time() + 10
                    while time.time() < end_wait:
                        try:
                            if not bool(_http_get_json("/loop_status")):
                                break
                        except Exception:
                            break
                        time.sleep(0.5)
                    print("[runner] Processing completed!")
                    return True
            else:
                stable = 0
        except Exception:
            pass

        time.sleep(poll_interval)

    print("[runner] Timeout waiting for idle state; proceeding to save anyway")
    return False


def save_artifacts(sid: str) -> dict:
    """Save history/cache and JSON artifacts to the run output directory."""
    out_dir = RUN_DIR if RUN_DIR is not None else gaia_run_dir(sid)
    out_dir.mkdir(parents=True, exist_ok=True)

    hist_path = out_dir / f"{sid}_history.pickle"
    cache_path = out_dir / f"{sid}_cache.pickle"
    logs_path = out_dir / f"{sid}_logs.json"
    sess_json_path = out_dir / f"{sid}_history.json"

    print("[runner] Saving artifacts...")
    try:
        _http_post_json("/save_to_file_custom", {"history_path": str(hist_path), "cache_path": str(cache_path)})
        print("  [runner] Saved history/cache pickles")
    except Exception as e:
        print(f"  [runner] Failed to save pickles: {e}")

    try:
        logs = _http_get_json("/logs")
        with logs_path.open("w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)
        print("  [runner] Saved logs JSON")
    except Exception as e:
        print(f"  [runner] Failed to save logs: {e}")

    try:
        sess = _http_get_json("/getSessionHistory")
        with sess_json_path.open("w", encoding="utf-8") as f:
            json.dump(sess, f, ensure_ascii=False, indent=2)
        print("  [runner] Saved session history JSON")
    except Exception as e:
        print(f"  [runner] Failed to save session history: {e}")

    print("[runner] All artifacts saved!")
    return {
        "history_pickle": str(hist_path),
        "cache_pickle": str(cache_path),
        "logs_json": str(logs_path),
        "session_history_json": str(sess_json_path),
    }


def monitor_and_save(sid: str):
    """Wait for a definitive end signal then save. Simpler and robust.
    Strategy:
      1) Wait for GroupChatTermination to appear in session history
      2) Stop loop (idempotent) and wait briefly for backend to flush
      3) Ensure history stabilized for a short quiet window, then save
    """
    terminated = wait_until_terminated(poll_interval=1.0, max_wait_sec=900)
    if not terminated:
        print("鈿狅笍  Timeout waiting for GroupChatTermination; saving anyway")
        wait_until_idle(poll_interval=2.0, stable_checks=2, max_wait_sec=30)

    # Ensure loop is stopped (safe if already stopped)
    try:
        if bool(_http_get_json("/loop_status")):
            _http_post_json("/stop_loop")
    except Exception:
        pass

    # Give backend a brief flush window and wait for history to stabilize
    import time as _t
    last_count = -1
    stable = 0
    for _ in range(10):  # up to ~5s
        try:
            sess = _http_get_json("/getSessionHistory")
            cur = sess.get("current_session"); mh = sess.get("message_history", {})
            session = mh.get(str(cur), mh.get(cur, {})) if isinstance(mh, dict) else {}
            msgs = session.get("messages", []) if isinstance(session, dict) else []
            cnt = len(msgs)
            if cnt == last_count:
                stable += 1
                if stable >= 2:  # two consecutive polls unchanged
                    break
            else:
                stable = 0
                last_count = cnt
        except Exception:
            pass
        _t.sleep(0.5)

    save_artifacts(sid)

    # Auto-exit the runner (and close Web UI) if requested
    from signal import SIGINT
    import os as _os
    if AUTO_EXIT:
        try:
            _os.kill(_os.getpid(), SIGINT)
        except Exception:
            pass


def main():
    global BASE_URL, RUN_DIR, RUN_LABEL, AUTO_EXIT

    parser = argparse.ArgumentParser(description="Simulation runner for agdebugger")
    parser.add_argument("--dataset", default=env_get("M1_DATASET", "GAIA"), choices=["GAIA", "gaia", "scenario", "SCENARIO"], help="Input dataset mode (default from M1_DATASET)")
    parser.add_argument("--scenario", default="1", help="Scenario ID for handcrafted local inputs")
    parser.add_argument("--index", type=int, default=int(env_get("GAIA_INDEX", 0)), help="GAIA sample index")
    parser.add_argument("--level", type=int, default=int(env_get("GAIA_LEVEL", 3)), help="GAIA level")
    parser.add_argument("--year", default=env_get("GAIA_YEAR", "2023"), help="GAIA year")
    parser.add_argument("--split", default=env_get("GAIA_SPLIT", "validation"), help="GAIA split")
    parser.add_argument("--gaia-root", default=env_get("GAIA_ROOT", str(PROJECT_ROOT / "datasets" / "gaia")), help="GAIA root directory")
    parser.add_argument("--port", default="8081", help="AgDebugger port (default: 8081)")
    parser.add_argument("--model", default=env_get("M1_MODEL", env_get("OPENAI_MODEL", "gpt-4o")), help="Model to use")
    parser.add_argument("--add-system-prompt", action="store_true", help="Include system prompt before the orchestrator message thread")
    parser.add_argument(
        "--system-prompt-template",
        default="1",
        choices=["1", "2"],
        help="Select the base system prompt template when --add-system-prompt is enabled (default: 1)",
    )
    parser.add_argument("--round", help="Round tag for this run, e.g., 1, 2, 3")
    parser.add_argument("--auto-exit", action="store_true", help="Exit runner automatically after artifacts are saved")
    parser.add_argument("--task-source", default="content", choices=["content", "question"], help="Scenario mode only: 'content' uses first human history entry; 'question' uses top-level question/task/query")
    args = parser.parse_args()

    task, run_label, dataset_meta = load_task_spec(args)

    BASE_URL = f"http://127.0.0.1:{args.port}/api"
    RUN_LABEL = run_label
    if str(args.dataset).strip().lower() == "gaia":
        RUN_DIR = gaia_run_dir(run_label, args.round)
    else:
        RUN_DIR = PROJECT_ROOT / "logs" / run_label
    if args.round:
        RUN_DIR = RUN_DIR if str(args.dataset).strip().lower() == "gaia" else (RUN_DIR / str(args.round))
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    AUTO_EXIT = bool(args.auto_exit)

    llm_record_dir = RUN_DIR / "record" / "llm"
    llm_record_dir.mkdir(parents=True, exist_ok=True)

    import os
    os.environ["AGDEBUGGER_UVICORN_ACCESS_LOG"] = "false"
    os.environ["AGDEBUGGER_UVICORN_LOG_LEVEL"] = "warning"
    os.environ["M1_SCENARIO_ID"] = run_label
    os.environ["M1_MODEL"] = args.model
    os.environ["M1_SYSTEM_PROMPT_TEMPLATE"] = str(args.system_prompt_template)
    os.environ["M1_ENABLE_LLM_RECORD"] = "true"
    os.environ["M1_LLM_RECORD_DIR"] = str(llm_record_dir)
    os.environ.setdefault("M1_CODE_EXECUTOR", "local")

    print(f"[{run_label}][record] start")
    print(f"Dataset={args.dataset} RunLabel={run_label}")
    if dataset_meta:
        print(f"TaskMeta={json.dumps(dataset_meta, ensure_ascii=False)}")
        try:
            session_meta_path = RUN_DIR / "session_metadata.json"
            session_meta_path.write_text(json.dumps(dataset_meta, ensure_ascii=False, indent=2), encoding="utf-8")
            record_session_meta_path = RUN_DIR / "record" / "session_metadata.json"
            record_session_meta_path.parent.mkdir(parents=True, exist_ok=True)
            record_session_meta_path.write_text(json.dumps(dataset_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[runner] Failed to persist session metadata: {exc}")
    if dataset_meta and dataset_meta.get("split_root"):
        os.environ.setdefault("M1_FS_BASE_PATH", str(dataset_meta["split_root"]))

    try:
        from autogen_ext.teams.magentic_one import MagenticOne  # type: ignore
        _orig_m1_init = MagenticOne.__init__

        def _patched_m1_init(
            self,
            client,
            hil_mode: bool = False,
            input_func=None,
            code_executor=None,
            websurfer_kwargs: dict | None = None,
            filesurfer_base_path: str | None = None,
            code_executor_kwargs: dict | None = None,
        ):
            sid = RUN_LABEL or args.scenario
            run_dir = RUN_DIR if RUN_DIR is not None else gaia_run_dir(sid)
            screenshot_dir = run_dir / "websurfer_screenshot"
            downloads_dir = run_dir / "downloads"
            workspace_dir = run_dir / "workspace"
            record_dir = run_dir / "record"
            for directory in (screenshot_dir, downloads_dir, workspace_dir, record_dir):
                directory.mkdir(parents=True, exist_ok=True)

            browser_data_dir = os.environ.get(
                "M1_WS_BROWSER_DATA_DIR",
                str(gaia_websurfer_profile_dir()),
            )
            if websurfer_kwargs is None:
                headless = os.environ.get("M1_WS_HEADLESS", "false").lower() == "true"
                animate = os.environ.get("M1_WS_ANIMATE", "false").lower() == "true"
                record_video = os.environ.get("M1_WS_RECORD_VIDEO", "true").lower() == "true"
                slow_mo = int(os.environ.get("M1_WS_SLOW_MO", "200"))
                browser = os.environ.get("M1_WS_BROWSER_CHANNEL", "msedge")
                search = default_search_engine()
                proxy_settings = build_playwright_proxy_settings()
                user_agent = os.environ.get(
                    "M1_WS_USER_AGENT",
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36 Edg/139.0.0.0",
                )
                websurfer_kwargs = {
                    "debug_dir": str(screenshot_dir),
                    "to_save_screenshots": True,
                    "downloads_folder": str(downloads_dir),
                    "headless": headless,
                    "animate_actions": animate,
                    "record_video": record_video,
                    "search_engine": search,
                    "browser_data_dir": browser_data_dir,
                    "browser_channel": browser,
                    "playwright_launch_options": {
                        "slow_mo": slow_mo,
                        "args": [
                            "--disable-blink-features=AutomationControlled",
                            "--disable-infobars",
                        ],
                    },
                    "playwright_context_options": {
                        "record_video_dir": str(record_dir),
                        "user_agent": user_agent,
                        "locale": "en-US",
                        "extra_http_headers": {"Accept-Language": "en-US,en;q=0.9"},
                    },
                }
                if proxy_settings:
                    websurfer_kwargs["playwright_launch_options"]["proxy"] = proxy_settings
                if ignore_https_errors():
                    websurfer_kwargs["playwright_context_options"]["ignore_https_errors"] = True
            if filesurfer_base_path is None:
                filesurfer_base_path = os.environ.get("M1_FS_BASE_PATH", str(run_dir))
            if code_executor_kwargs is None:
                code_executor_kwargs = {"work_dir": str(workspace_dir)}

            signature = inspect.signature(_orig_m1_init)
            supported = set(signature.parameters)
            call_kwargs = {}
            optional_kwargs = {
                "hil_mode": hil_mode,
                "input_func": input_func,
                "code_executor": code_executor,
                "websurfer_kwargs": websurfer_kwargs,
                "filesurfer_base_path": filesurfer_base_path,
                "code_executor_kwargs": code_executor_kwargs,
                "add_system_prompt": bool(args.add_system_prompt),
            }
            for key, value in optional_kwargs.items():
                if key in supported:
                    call_kwargs[key] = value

            while True:
                try:
                    return _orig_m1_init(self, client, **call_kwargs)
                except TypeError as exc:
                    message = str(exc)
                    removed = False
                    for key in list(call_kwargs):
                        if f"'{key}'" in message and "unexpected keyword argument" in message:
                            call_kwargs.pop(key, None)
                            removed = True
                            break
                    if removed:
                        continue
                    raise

        MagenticOne.__init__ = _patched_m1_init  # type: ignore

        try:
            from autogen_ext.agents.file_surfer import FileSurfer  # type: ignore
            _orig_fs_init = FileSurfer.__init__

            def _patched_fs_init(self, name, model_client, description=FileSurfer.DEFAULT_DESCRIPTION, base_path=None):
                if base_path is None:
                    base_path = os.environ.get("M1_FS_BASE_PATH", str(PROJECT_ROOT))
                base_path = _safe_filesurfer_cwd(base_path)
                return _orig_fs_init(self, name, model_client, description, base_path)

            FileSurfer.__init__ = _patched_fs_init  # type: ignore
        except Exception as e:
            print(f"[runner] Failed to patch FileSurfer base_path: {e}")

        print(f"WebSurfer shots: {RUN_DIR / 'websurfer_screenshot'} | downloads: {RUN_DIR / 'downloads'}")
    except Exception as e:
        print(f"[runner] Failed to inject websurfer kwargs: {e}")

    try:
        print(f"[{run_label}][record] task loaded")

        task_thread = threading.Thread(target=send_task_when_ready, args=(task,), daemon=True)
        task_thread.start()

        saver_thread = threading.Thread(target=monitor_and_save, args=(run_label,), daemon=True)
        saver_thread.start()

        sys.argv = [
            "agdebugger",
            "scripts.m1_runtime_smoke_test:get_full_m1_team",
            "--port", str(args.port),
        ]

        print(f"[{run_label}][record] Starting AgDebugger...")
        print("  Web UI will open automatically")
        print("  Task will be sent automatically when ready")
        print("  Press Ctrl+C to stop")

        from agdebugger.cli import main_cli
        main_cli()

    except KeyboardInterrupt:
        print(f"\n[{run_label}][record] stopped by user")
    except Exception as e:
        print(f"[{run_label}][record] error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()









