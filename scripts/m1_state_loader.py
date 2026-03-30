#!/usr/bin/env python3
"""
State Loader for agdebugger.

Purpose:
- Restore a previous run's state using the saved pickle files (history/cache)
- Launch the agdebugger WebUI with the restored session(s)
- Behaves like running the CLI directly and stays running until Ctrl+C
"""

import argparse
import inspect
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
AGDEBUGGER_SRC = PROJECT_ROOT / "src" / "agdebugger" / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(AGDEBUGGER_SRC))

from m1_runtime_debugger.env import (
    configure_warning_filters,
    gaia_restored_session_dir,
    gaia_websurfer_profile_dir,
    load_project_dotenv,
)
from scripts.websurfer_env import build_playwright_proxy_settings, default_search_engine, ignore_https_errors

load_project_dotenv()
configure_warning_filters()

DEFAULT_TEAM_MODULE = "scripts.m1_runtime_smoke_test:get_full_m1_team"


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


def _default_filesurfer_base_path(run_dir: Path) -> str:
    explicit = os.environ.get("M1_FS_BASE_PATH")
    if explicit:
        return explicit

    gaia_root = os.environ.get("GAIA_ROOT")
    gaia_year = os.environ.get("GAIA_YEAR")
    gaia_split = os.environ.get("GAIA_SPLIT")
    if gaia_root and gaia_year and gaia_split:
        candidate = Path(gaia_root) / gaia_year / gaia_split
        candidate = candidate.expanduser()
        if candidate.exists():
            return str(candidate)

    return str(run_dir)


def resolve_paths(scenario: str | None, history: str | None, cache: str | None) -> tuple[Path, Path | None]:
    if history:
        history_path = Path(history)
    elif scenario:
        history_path = PROJECT_ROOT / "logs" / f"scenario_{scenario}" / f"scenario_{scenario}_history.pickle"
    else:
        raise ValueError("Either --history or --scenario must be provided")

    cache_path = None
    if cache:
        cache_path = Path(cache)
    elif scenario:
        candidate = PROJECT_ROOT / "logs" / f"scenario_{scenario}" / f"scenario_{scenario}_cache.pickle"
        if candidate.exists():
            cache_path = candidate

    return history_path, cache_path


def _patch_magentic_one(run_dir: Path) -> None:
    from autogen_ext.teams.magentic_one import MagenticOne

    original_init = MagenticOne.__init__
    screenshot_dir = run_dir / "websurfer_screenshot"
    downloads_dir = run_dir / "downloads"
    workspace_dir = run_dir / "workspace"
    record_dir = run_dir / "record"
    for directory in (screenshot_dir, downloads_dir, workspace_dir, record_dir):
        directory.mkdir(parents=True, exist_ok=True)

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
        browser_data_dir = os.environ.get(
            "M1_WS_BROWSER_DATA_DIR",
            str(gaia_websurfer_profile_dir() if not os.environ.get("M1_SCENARIO_ID") else (PROJECT_ROOT / "logs" / "websurfer_profile")),
        )
        if websurfer_kwargs is None:
            headless = os.environ.get("M1_WS_HEADLESS", "false").lower() == "true"
            animate = os.environ.get("M1_WS_ANIMATE", "false").lower() == "true"
            record_video = os.environ.get("M1_WS_RECORD_VIDEO", "true").lower() == "true"
            slow_mo = int(os.environ.get("M1_WS_SLOW_MO", "200"))
            browser = os.environ.get("M1_WS_BROWSER_CHANNEL", "msedge")
            search = default_search_engine()
            user_agent = os.environ.get(
                "M1_WS_USER_AGENT",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36 Edg/139.0.0.0",
            )
            proxy_settings = build_playwright_proxy_settings()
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
            filesurfer_base_path = _default_filesurfer_base_path(run_dir)
        if code_executor_kwargs is None:
            code_executor_kwargs = {"work_dir": os.environ.get("M1_CODE_WORK_DIR", str(workspace_dir))}

        signature = inspect.signature(original_init)
        supported = set(signature.parameters)
        call_kwargs = {}
        optional_kwargs = {
            "hil_mode": hil_mode,
            "input_func": input_func,
            "code_executor": code_executor,
            "websurfer_kwargs": websurfer_kwargs,
            "filesurfer_base_path": filesurfer_base_path,
            "code_executor_kwargs": code_executor_kwargs,
            "add_system_prompt": os.environ.get("M1_ADD_SYSTEM_PROMPT", "false").lower() == "true",
        }
        for key, value in optional_kwargs.items():
            if key in supported:
                call_kwargs[key] = value

        while True:
            try:
                return original_init(self, client, **call_kwargs)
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

    MagenticOne.__init__ = _patched_m1_init  # type: ignore[assignment]

    try:
        from autogen_ext.agents.file_surfer import FileSurfer

        original_fs_init = FileSurfer.__init__

        def _patched_fs_init(self, name, model_client, description=FileSurfer.DEFAULT_DESCRIPTION, base_path=None):
            if base_path is None:
                base_path = os.environ.get("M1_FS_BASE_PATH", str(PROJECT_ROOT))
            base_path = _safe_filesurfer_cwd(base_path)
            return original_fs_init(self, name, model_client, description, base_path)

        FileSurfer.__init__ = _patched_fs_init  # type: ignore[assignment]
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore agdebugger state from saved pickle files and launch UI")
    parser.add_argument("--scenario", help="Scenario id to auto-pick files from ../logs/scenario_{id}/...")
    parser.add_argument("--history", help="Path to history pickle (multi-session bundle supported)")
    parser.add_argument("--cache", help="Path to cache pickle (with team_id if available)")
    parser.add_argument("--module", default=DEFAULT_TEAM_MODULE, help="Team module to load (default: %(default)s)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default="8081")
    parser.add_argument("--quiet", action="store_true", help="Reduce uvicorn access logs")
    args = parser.parse_args()

    try:
        history_path, cache_path = resolve_paths(args.scenario, args.history, args.cache)
    except Exception as exc:
        print(f"Error: {exc}")
        sys.exit(2)

    if not history_path.exists():
        print(f"Error: history file not found: {history_path}")
        sys.exit(2)
    if cache_path is not None and not cache_path.exists():
        print(f"Warning: cache file not found, proceeding without cache: {cache_path}")
        cache_path = None

    run_dir = Path(
        os.environ.get("M1_SESSION_OUT_DIR")
        or (PROJECT_ROOT / "logs" / f"scenario_{args.scenario}" if args.scenario else gaia_restored_session_dir())
    )
    llm_record_dir = run_dir / "record" / "llm"
    llm_record_dir.mkdir(parents=True, exist_ok=True)
    os.environ["M1_ENABLE_LLM_RECORD"] = "true"
    os.environ["M1_LLM_RECORD_DIR"] = str(llm_record_dir)

    if args.quiet:
        os.environ["AGDEBUGGER_UVICORN_ACCESS_LOG"] = "false"
        os.environ["AGDEBUGGER_UVICORN_LOG_LEVEL"] = "warning"

    sys.argv = [
        "agdebugger",
        args.module,
        "--host",
        args.host,
        "--port",
        args.port,
        "--history",
        str(history_path),
    ]
    if cache_path is not None:
        sys.argv.extend(["--cache", str(cache_path)])

    print("Launching agdebugger with restored state:")
    print(f"   module  : {args.module}")
    print(f"   history : {history_path}")
    print(f"   cache   : {cache_path if cache_path else '(none)'}")
    print(f"   url     : http://{args.host}:{args.port}")
    print("   Press Ctrl+C to stop.")

    try:
        _patch_magentic_one(run_dir)
    except Exception:
        pass

    from agdebugger.cli import main_cli

    main_cli()


if __name__ == "__main__":
    main()
