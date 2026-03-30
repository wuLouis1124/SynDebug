import argparse
import asyncio
import sys
from pathlib import Path

# Ensure project root is importable even when CWD is not the repo root.
try:
    _PROJECT_ROOT = Path(__file__).absolute().parent
except Exception:
    _PROJECT_ROOT = Path.cwd()
_SRC_ROOT = _PROJECT_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from env import BASE_DIR, load_settings_from_env
from data_loader.gaia_dataset import load_gaia_example, pick_field
from data_loader.task_builder import build_task
from agent.m1_runner import run_m1_once

from debugger import DebuggerConfig, DebuggerMode, DebuggerRecorder, DebuggerReplayer


def _resolve_path_from_base(p: str) -> Path:
    """Relative paths are anchored at project root BASE_DIR."""
    pp = Path(p)
    if pp.is_absolute():
        return pp
    return BASE_DIR / pp


def parse_args():
    s = load_settings_from_env()

    ap = argparse.ArgumentParser()
    ap.add_argument("--gaia_root", default=s.gaia_root)
    ap.add_argument("--year", default=s.year)
    ap.add_argument("--split", default=s.split_name)
    ap.add_argument("--index", type=int, default=s.index)
    ap.add_argument("--level", type=int, default=s.level)

    ap.add_argument("--model", default=s.model_name)
    ap.add_argument("--base_url", default=s.base_url)
    ap.add_argument("--api_key", default=s.api_key)

    ap.add_argument("--docker_image", default=s.docker_image)
    ap.add_argument("--runs_subdir", default=s.runs_subdir)

    ap.add_argument("--timeout", type=int, default=s.timeout_s)
    ap.add_argument("--max_retries", type=int, default=s.max_retries)

    # Debugger args
    ap.add_argument("--dbg_mode", choices=[m.value for m in DebuggerMode], default=DebuggerMode.OFF.value)
    ap.add_argument("--dbg_run_id", default=None)

    # For replay
    ap.add_argument("--dbg_record_dir", default=None, help="Path to <run>/record directory containing history.pickle/checkpoints.pickle")
    ap.add_argument("--dbg_cutoff", type=int, default=None, help="Cutoff timestamp (AGDebugger semantics)")
    ap.add_argument(
        "--dbg_edit_as_input",
        nargs="?",
        const="",
        default=None,
        help="Inject a new input after loading the cutoff checkpoint. "
        "Provide plain text, or '@path/to/message.json' to load a serialized message.",
    )
    ap.add_argument(
        "--dbg_llm_inject_spec",
        default=None,
        help="Optional request-level LLM injection spec json path. "
        "Accepts '/path/to/spec.json' or '@/path/to/spec.json'.",
    )


    return ap.parse_args()


async def main():
    args = parse_args()

    gaia_root = _resolve_path_from_base(args.gaia_root)
    out_dir = _resolve_path_from_base(args.runs_subdir)

    ex, parquet_path, split_root = load_gaia_example(
        gaia_root=gaia_root,
        year=str(args.year),
        split_name=str(args.split),
        index=int(args.index),
        level=int(args.level),
    )

    task_id = pick_field(ex, "task_id", default=f"idx_{args.index}")

    task = build_task(
        ex,
        index=int(args.index),
        gaia_root=gaia_root,
        split_root=split_root,
    )

    print(f"\n=== Inputs ===")
    print(f"Project BASE_DIR: {BASE_DIR}")
    print(f"GAIA root:        {gaia_root}")
    print(f"Split root:       {split_root}")
    print(f"Parquet:          {parquet_path}")
    print(f"INDEX={args.index} TASK_ID={task_id}")
    print(f"OUT dir:          {out_dir}\n")

    if not args.api_key:
        raise RuntimeError(
            "API key is empty. Please set OPENAI_API_KEY in your environment or .env file, "
            "or pass --api_key explicitly (not recommended to hardcode)."
        )

    dbg_mode = DebuggerMode(args.dbg_mode)

    # Build debugger objects (record/replay separated).
    debugger_recorder = None
    debugger_replayer = None

    if dbg_mode == DebuggerMode.RECORD:
        cfg = DebuggerConfig(
            mode=dbg_mode,
            runs_root=out_dir,
            run_id=args.dbg_run_id,
            meta={
                "task_id": task_id,
                "gaia_index": int(args.index),
                "gaia_level": int(args.level),
                "model": args.model,
                "base_url": args.base_url,
            },
        )
        debugger_recorder = DebuggerRecorder(cfg)

    elif dbg_mode == DebuggerMode.REPLAY:
        if args.dbg_record_dir is None or args.dbg_cutoff is None:
            raise ValueError("Replay requires --dbg_record_dir and --dbg_cutoff")
        if args.dbg_edit_as_input == "":
            raise ValueError(
                "Replay input injection requires a payload. "
                "Example: --dbg_edit_as_input \"...\" or --dbg_edit_as_input \"@path/to/message.json\""
            )

        record_dir = _resolve_path_from_base(args.dbg_record_dir)
        input_path = None
        input_content = None
        if args.dbg_edit_as_input is not None:
            raw = str(args.dbg_edit_as_input)
            if raw.startswith("@"):
                p = raw[1:].strip()
                if not p:
                    raise ValueError("Empty @path for --dbg_edit_as_input")
                input_path = _resolve_path_from_base(p)
                if not input_path.exists():
                    raise ValueError(f"Input JSON not found: {input_path}")
            else:
                input_content = raw
        cfg = DebuggerConfig(
            mode=dbg_mode,
            runs_root=out_dir,
            run_id=args.dbg_run_id,
            record_dir=record_dir,
            cutoff_timestamp=int(args.dbg_cutoff),
            input_message_path=input_path,
            input_message_content=input_content,
            meta={
                "task_id": task_id,
                "gaia_index": int(args.index),
                "gaia_level": int(args.level),
                "model": args.model,
                "base_url": args.base_url,
            },
        )
        debugger_replayer = DebuggerReplayer(cfg)

        # Also record the replay branch as a new run
        replay_run_id = cfg.run_id or f"replay_t{args.dbg_cutoff}"
        rec_cfg = DebuggerConfig(
            mode=DebuggerMode.RECORD,
            runs_root=out_dir,
            run_id=replay_run_id,
            meta={
                "replay_from": str(record_dir),
                "cutoff_timestamp": int(args.dbg_cutoff),
                "task_id": task_id,
            },
        )
        debugger_recorder = DebuggerRecorder(rec_cfg)

    # LLM monkeypatch config (always log at LLM-call granularity when debugger is on)
    llm_patch_cfg = None
    if debugger_recorder is not None:
        llm_inject_spec_path = None
        if dbg_mode == DebuggerMode.REPLAY and args.dbg_llm_inject_spec:
            spec_raw = str(args.dbg_llm_inject_spec).strip()
            if spec_raw.startswith("@"):
                spec_raw = spec_raw[1:].strip()
            llm_inject_spec_path = _resolve_path_from_base(spec_raw)
            if not llm_inject_spec_path.exists():
                raise ValueError(f"LLM inject spec not found: {llm_inject_spec_path}")

        llm_patch_cfg = {
            "run_dir": debugger_recorder.run_dir,
            "tag": ("replay" if dbg_mode == DebuggerMode.REPLAY else "record"),
            "mode": dbg_mode.value,
            "inject_spec_path": str(llm_inject_spec_path) if llm_inject_spec_path else None,
        }

    await run_m1_once(
        task=task,
        ex=ex,
        gaia_root=gaia_root,
        out_dir=out_dir,
        docker_image=args.docker_image,
        model_name=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        timeout_s=int(args.timeout),
        max_retries=int(args.max_retries),
        # NEW: debugger hooks
        debugger_recorder=debugger_recorder,
        debugger_replayer=debugger_replayer,
        llm_patch_cfg=llm_patch_cfg,
    )


if __name__ == "__main__":
    asyncio.run(main())
