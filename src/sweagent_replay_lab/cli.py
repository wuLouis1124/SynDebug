from __future__ import annotations

import argparse
import traceback
import warnings
from pathlib import Path
from typing import Any

from .artifacts import get_run_paths, write_json
from .runner import record_run, replay_run
from .utils import ensure_dir, utcnow_iso

try:
    from requests.exceptions import RequestsDependencyWarning
except Exception:  # pragma: no cover - requests may be unavailable in some contexts
    RequestsDependencyWarning = Warning

warnings.filterwarnings("ignore", category=RequestsDependencyWarning)
warnings.filterwarnings(
    "ignore",
    message=r".*'sweagent\.run\.run' found in sys\.modules after import of package 'sweagent\.run'.*",
    category=RuntimeWarning,
)


def _write_error(run_id: str, mode: str, exc: BaseException) -> None:
    run_paths = get_run_paths(run_id)
    mode_dir = run_paths.record_dir if mode == "record" else run_paths.replay_dir
    ensure_dir(mode_dir)
    error_payload: dict[str, Any] = {
        "mode": mode,
        "run_id": run_id,
        "time": utcnow_iso(),
        "error": repr(exc),
        "traceback": traceback.format_exc(),
    }
    write_json(mode_dir / "error.json", error_payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sweagent_replay_lab",
        description="In-process record/replay (branching replay) prototype for SWE-agent.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    record = subparsers.add_parser("record", help="Run SWE-agent and record LLM calls.")
    record.add_argument("--run_id", required=True, help="Run identifier under runs/<run_id>.")
    record.add_argument("--instance_id", required=True, help="SWE-bench instance id.")
    record.add_argument(
        "--max_instances",
        type=int,
        default=5,
        help="Try up to K instances until a failure is found (default: 5).",
    )
    record.add_argument(
        "--sweagent_args",
        default=None,
        help="Quoted argument string passed to SWE-agent CLI.",
    )

    replay = subparsers.add_parser(
        "replay", help="Replay a recorded run with injection at a chosen step."
    )
    replay.add_argument("--run_id", required=True, help="Run identifier under runs/<run_id>.")
    replay.add_argument(
        "--inject_step",
        type=int,
        required=True,
        help="Step index at which to inject before LLM action generation.",
    )
    replay.add_argument(
        "--inject_mode",
        default="append_user_message",
        help="Injection mode (default: append_user_message).",
    )
    replay.add_argument(
        "--inject_text",
        default=(
            "[INJECT] Please be extra careful and re-check file paths before editing."
        ),
        help="Injection text for append_* modes or replacement text for messages[-1] in rewrite_prev_and_replace_input mode.",
    )
    replay.add_argument(
        "--rewrite_text",
        default="",
        help=(
            "Rewrite text used by inject_mode=rewrite_prev_and_replace_input "
            "(replaces messages[-2])."
        ),
    )
    replay.add_argument(
        "--interactive",
        action="store_true",
        help="Dump inject_request.json and pause for inject_patch.json editing.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "record":
            manifest = record_run(
                run_id=args.run_id,
                instance_id=args.instance_id,
                max_instances=args.max_instances,
                sweagent_args=args.sweagent_args,
            )
            run_paths = get_run_paths(args.run_id)
            print(f"[record] Completed. Artifacts: {run_paths.record_dir}")
            print(f"[record] Instance: {manifest.get('selected_instance_id')}")
            return 0

        if args.command == "replay":
            manifest = replay_run(
                run_id=args.run_id,
                inject_step=args.inject_step,
                inject_mode=args.inject_mode,
                inject_text=args.inject_text,
                rewrite_text=args.rewrite_text,
                interactive=args.interactive,
            )
            run_paths = get_run_paths(args.run_id)
            print(f"[replay] Completed. Artifacts: {run_paths.replay_dir}")
            print(f"[replay] Inject step: {manifest.get('inject_step')}")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    except Exception as exc:  # noqa: BLE001 - we log the error details
        run_id = getattr(args, "run_id", "unknown")
        mode = getattr(args, "command", "unknown")
        _write_error(run_id=run_id, mode=mode, exc=exc)
        print(f"[sweagent-replay-lab] Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
