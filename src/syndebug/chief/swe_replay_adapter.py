from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from syndebug.chief.path_config import CHIEF_SWE_ROOT, ensure_project_sys_paths

ensure_project_sys_paths()

from m1_runtime_debugger.env import load_project_dotenv
from syndebug.chief.chief_swe_adapter import (
    _swe_python_env as _shared_swe_python_env,
    default_output_root,
    derive_swe_run_artifacts,
    get_swe_run_paths,
    load_swe_record_context,
)
from syndebug.chief.swe_patch_eval import ensure_local_swebench_image, evaluate_swe_patch
from syndebug.chief.swe_history_adapter import build_swe_semantic_log

load_project_dotenv(override=False)


CANONICAL_REPLAY_FILES = [
    "sweagent_stdout.log",
    "sweagent_stderr.log",
    "llm_replay.jsonl",
    "llm_debug.log",
    "trajectory.json",
    "inject_report.json",
    "manifest.json",
]


def _load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _swe_python_env() -> Dict[str, str]:
    return _shared_swe_python_env()


def _build_injection_payload(suggestion: Dict[str, Any]) -> Dict[str, str]:
    step = int(suggestion.get("step"))
    category = str(suggestion.get("category") or "wrong_information").strip()
    replacement = str(suggestion.get("replacement_text") or "").strip()
    if not replacement:
        raise ValueError("Missing replacement_text in replay suggestion")

    if category == "wrong_information":
        return {
            "inject_mode": "rewrite_prev_and_replace_input",
            "rewrite_text": replacement,
            "inject_text": (
                "Use the corrected output above as the authoritative result for this step. "
                "Continue from it and produce the next action consistently."
            ),
            "inject_text_rendered": replacement,
        }

    inject_text = (
        f"[ORACLE OUTPUT OVERRIDE FOR STEP {step}]\n"
        "Replace the normal output for this step with the corrected output below.\n\n"
        f"{replacement}\n\n"
        "Use this corrected output as the authoritative result for this step and continue from it."
    )
    return {
        "inject_mode": "append_user_message",
        "rewrite_text": "",
        "inject_text": inject_text,
        "inject_text_rendered": inject_text,
    }


def _copy_canonical_replay(run_id: str, output_dir: Path) -> Dict[str, str]:
    run_paths = get_swe_run_paths(run_id)
    replay_dir = run_paths["replay_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    copied: Dict[str, str] = {}
    for name in CANONICAL_REPLAY_FILES:
        src = replay_dir / name
        if not src.exists():
            continue
        dest = output_dir / name
        shutil.copy2(src, dest)
        copied[name] = str(dest)
    return copied


def _extract_sweagent_output_dir(manifest: Dict[str, Any]) -> Path | None:
    argv = manifest.get("sweagent_argv")
    if isinstance(argv, list):
        for index, token in enumerate(argv):
            if token in {"--output_dir", "--output-dir"} and index + 1 < len(argv):
                raw = str(argv[index + 1] or "").strip()
                if raw:
                    return Path(raw).resolve()
            if isinstance(token, str) and token.startswith("--output_dir="):
                raw = token.split("=", 1)[1].strip()
                if raw:
                    return Path(raw).resolve()
    trajectory_path = str(manifest.get("trajectory_path") or "").strip()
    if trajectory_path:
        candidate = Path(trajectory_path).resolve().parent / "sweagent_output"
        if candidate.exists():
            return candidate
    return None


def _copy_prediction_artifact(predictions_path: Path | None, output_dir: Path) -> str | None:
    if predictions_path is None or not predictions_path.exists():
        return None
    dest = output_dir / "preds.json"
    shutil.copy2(predictions_path, dest)
    return str(dest)


def _mirror_replay_artifacts(run_id: str) -> Dict[str, str]:
    run_paths = get_swe_run_paths(run_id)
    replay_dir = run_paths["replay_dir"]
    mirror_dir = default_output_root(run_id) / "substrate" / "replay"
    mirror_dir.mkdir(parents=True, exist_ok=True)
    copied: Dict[str, str] = {}
    for name in CANONICAL_REPLAY_FILES:
        src = replay_dir / name
        if not src.exists():
            continue
        dest = mirror_dir / name
        shutil.copy2(src, dest)
        copied[name] = str(dest)
    return copied


def _manifest_status(manifest: Dict[str, Any]) -> str:
    if manifest.get("resolved") is True:
        return "ok"
    exit_code = manifest.get("exit_code")
    if exit_code not in (None, 0):
        return "runtime_error"
    if manifest.get("exception"):
        return "runtime_error"
    return "failed"


def run_swe_static_replay(*, run_id: str, suggestion: Dict[str, Any], output_dir: str | Path) -> Dict[str, Any]:
    derive_swe_run_artifacts(run_id)
    output_dir = Path(output_dir).resolve()
    inject_step = int(suggestion.get("step"))
    injection = _build_injection_payload(suggestion)
    record_context = load_swe_record_context(run_id)
    selected_instance_id = str(record_context.get("selected_instance_id") or "").strip()

    should_prepare_local_image = (
        str(os.getenv("SWEAGENT_PREPARE_LOCAL_IMAGES") or "").strip().lower() in {"1", "true", "yes", "on"}
        or str(os.getenv("SWEAGENT_SWEBENCH_SPLIT") or "").strip().lower() == "dev"
        or str(os.getenv("SWEBENCH_EVAL_MODE") or "").strip().lower() == "local"
    )
    if should_prepare_local_image and selected_instance_id:
        prepare_result = ensure_local_swebench_image(
            instance_id=selected_instance_id,
            output_dir=output_dir,
            reuse_existing=True,
        )
        if not bool(prepare_result.get("prepared")):
            raise RuntimeError(
                f"Failed to prepare local SWE-bench image for {selected_instance_id}. "
                f"status={prepare_result.get('prepare_status')} "
                f"error={prepare_result.get('prepare_error')}"
            )

    env = _swe_python_env()
    cmd = [
        sys.executable,
        "-m",
        "sweagent_replay_lab",
        "replay",
        "--run_id",
        run_id,
        "--inject_step",
        str(inject_step),
        "--inject_mode",
        injection["inject_mode"],
        "--inject_text",
        injection["inject_text"],
    ]
    rewrite_text = injection.get("rewrite_text") or ""
    if rewrite_text:
        cmd.extend(["--rewrite_text", rewrite_text])

    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)

    copied = _copy_canonical_replay(run_id, output_dir)
    mirrored = _mirror_replay_artifacts(run_id)
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(
            f"SWE replay did not produce manifest.json. stdout={proc.stdout[:2000]} stderr={proc.stderr[:2000]}"
        )
    manifest = _load_json(manifest_path)
    sweagent_output_dir = _extract_sweagent_output_dir(manifest)
    predictions_path = (sweagent_output_dir / "preds.json").resolve() if sweagent_output_dir else None
    copied_predictions_path = _copy_prediction_artifact(predictions_path, output_dir)

    semantic_history_path = output_dir / "replay_semantic_history.json"
    alignment_path = output_dir / "replay_step_alignment.json"
    llm_replay_path = output_dir / "llm_replay.jsonl"
    trajectory_path = output_dir / "trajectory.json"
    semantic_payload: Dict[str, Any] = {"question": record_context.get("question") or "", "ground_truth": "", "history": []}
    semantic_error = None
    if llm_replay_path.exists() and trajectory_path.exists():
        try:
            semantic_payload = build_swe_semantic_log(
                llm_log_path=llm_replay_path,
                trajectory_path=trajectory_path,
                output_path=semantic_history_path,
                alignment_output_path=alignment_path,
                question=record_context.get("question") or "",
                ground_truth=record_context.get("ground_truth") or "",
            )
        except Exception as exc:
            semantic_error = f"{type(exc).__name__}: {exc}"
            semantic_history_path.write_text(json.dumps(semantic_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            (output_dir / "replay_semantic_history_error.json").write_text(
                json.dumps({"error": semantic_error}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    patch_eval = evaluate_swe_patch(
        predictions_path=predictions_path or (output_dir / "preds.json"),
        instance_id=record_context.get("selected_instance_id") or manifest.get("instance_id"),
        output_dir=output_dir,
    )

    result = {
        "status": _manifest_status(manifest),
        "terminated": bool(manifest.get("resolved") is True),
        "resolved": manifest.get("resolved"),
        "failure": manifest.get("failure"),
        "failure_reason": manifest.get("failure_reason"),
        "exception": manifest.get("exception"),
        "exit_code": manifest.get("exit_code"),
        "inject_step": inject_step,
        "output_dir": str(output_dir),
        "replay_dir": str(get_swe_run_paths(run_id)["replay_dir"]),
        "sweagent_output_dir": str(sweagent_output_dir) if sweagent_output_dir else None,
        "predictions_path": copied_predictions_path or (str(predictions_path) if predictions_path and predictions_path.exists() else None),
        "patch_generated": bool(patch_eval.get("patch_generated")),
        "patch_evaluated": bool(patch_eval.get("patch_evaluated")),
        "resolved_success": bool(patch_eval.get("resolved_success")),
        "evaluation_status": patch_eval.get("evaluation_status"),
        "evaluation_error": patch_eval.get("evaluation_error"),
        "patch_eval_path": str(output_dir / "patch_eval.json"),
        "patch_eval": patch_eval,
        "semantic_history_path": str(semantic_history_path),
        "alignment_path": str(alignment_path),
        "inject_translation": {
            "category": suggestion.get("category"),
            "inject_mode": injection.get("inject_mode"),
            "rewrite_text": injection.get("rewrite_text"),
            "inject_text": injection.get("inject_text_rendered"),
        },
        "copied_artifacts": copied,
        "mirrored_artifacts": mirrored,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "semantic_error": semantic_error,
    }
    return result
