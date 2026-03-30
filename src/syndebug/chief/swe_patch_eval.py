from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

ASE_ROOT = Path(__file__).resolve().parents[3]
if str(ASE_ROOT) not in sys.path:
    sys.path.insert(0, str(ASE_ROOT))

OFFICIAL_SWEBENCH_ROOT = ASE_ROOT / "SWE-bench"

from syndebug.chief.path_config import PROJECT_ROOT, ensure_project_sys_paths

ensure_project_sys_paths()


_SUBSET_MAP = {
    "lite": "swe-bench_lite",
    "verified": "swe-bench_verified",
    "multimodal": "swe-bench_multimodal",
}

_LOCAL_DATASET_NAME_MAP = {
    "lite": "princeton-nlp/SWE-bench_Lite",
    "verified": "princeton-nlp/SWE-bench_Verified",
    "multimodal": "princeton-nlp/SWE-bench_Multimodal",
}


def _docker_compatible_instance_id(instance_id: str) -> str:
    return str(instance_id or "").strip().replace("__", "_1776_")


def _normalize_local_path(path_value: str | None) -> str:
    raw = str(path_value or "").strip()
    if not raw:
        return raw
    if raw.startswith("/"):
        return str(Path(raw).resolve())
    match = None
    if os.name != "nt":
        import re

        match = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
    if match:
        drive = match.group(1).lower()
        suffix = match.group(2).replace("\\", "/")
        return str(Path(f"/mnt/{drive}/{suffix}").resolve())
    return str(Path(raw).resolve())


def _local_image_only(split: str | None = None) -> bool:
    return (
        str(os.environ.get("SWEAGENT_LOCAL_IMAGE_ONLY") or "").strip().lower() in {"1", "true", "yes", "on"}
        or str(os.environ.get("SWEAGENT_PREPARE_LOCAL_IMAGES") or "").strip().lower() in {"1", "true", "yes", "on"}
        or _resolve_eval_mode() == "local"
        or str(split or "").strip().lower() == "dev"
    )


def _resolve_eval_image_prefix(split: str | None = None) -> str:
    explicit = str(os.environ.get("SWEAGENT_EVAL_IMAGE_PREFIX") or "").strip().rstrip("/")
    if explicit:
        return explicit
    if _local_image_only(split):
        return ""
    return "docker.io/swebench"


def _expected_eval_image_name(instance_id: str, split: str | None = None) -> str:
    prefix = _resolve_eval_image_prefix(split)
    normalized_instance = str(instance_id or "").strip().lower()
    image_instance = _docker_compatible_instance_id(normalized_instance) if prefix else normalized_instance
    image = f"sweb.eval.x86_64.{image_instance}:latest".lower()
    return f"{prefix}/{image}".lower() if prefix else image


def _truncate_text(value: str, limit: int = 4000) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 15)] + "\n...[truncated]"


def _load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _dump_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_subset(subset: str | None = None) -> str:
    value = str(subset or os.getenv("SWEAGENT_SWEBENCH_SUBSET") or "verified").strip().lower()
    return value if value in _SUBSET_MAP else "verified"


def _resolve_split(split: str | None = None) -> str:
    return str(split or os.getenv("SWEAGENT_SWEBENCH_SPLIT") or "test").strip().lower() or "test"


def _resolve_eval_mode(mode: str | None = None) -> str:
    value = str(mode or os.getenv("SWEBENCH_EVAL_MODE") or "local").strip().lower()
    return value if value in {"local", "cloud"} else "local"


def _has_local_swebench() -> bool:
    if (OFFICIAL_SWEBENCH_ROOT / "swebench" / "harness" / "run_evaluation.py").exists():
        return True
    return importlib.util.find_spec("swebench") is not None


def _official_swebench_env() -> Dict[str, str]:
    env = os.environ.copy()
    if (OFFICIAL_SWEBENCH_ROOT / "swebench" / "harness" / "run_evaluation.py").exists():
        current = str(env.get("PYTHONPATH") or "").strip()
        env["PYTHONPATH"] = str(OFFICIAL_SWEBENCH_ROOT) + (os.pathsep + current if current else "")
    return env


def _resolve_predictions_row(payload: Any, instance_id: str | None) -> tuple[str, Dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("instance_id"), str):
        resolved_instance_id = str(payload.get("instance_id") or "").strip()
        return resolved_instance_id, payload

    if isinstance(payload, dict):
        if instance_id:
            row = payload.get(instance_id)
            if isinstance(row, dict):
                return instance_id, row
        if len(payload) == 1:
            key, row = next(iter(payload.items()))
            if isinstance(row, dict):
                return str(key).strip(), row

    raise RuntimeError("Unable to resolve prediction row from preds.json")


def _parse_results_payload(payload: Dict[str, Any], instance_id: str) -> Dict[str, Any]:
    resolved_ids = {str(item).strip() for item in (payload.get("resolved_ids") or payload.get("resolved") or [])}
    submitted_ids = {str(item).strip() for item in (payload.get("submitted_ids") or [])}
    completed_ids = {str(item).strip() for item in (payload.get("completed_ids") or [])}
    return {
        "completed": instance_id in completed_ids,
        "submitted": instance_id in submitted_ids,
        "resolved_success": instance_id in resolved_ids,
        "resolved_ids_count": len(resolved_ids),
        "submitted_ids_count": len(submitted_ids),
        "completed_ids_count": len(completed_ids),
    }


def _find_single_report(report_dir: Path) -> Path | None:
    if not report_dir.exists():
        return None
    reports = sorted(report_dir.glob("*.json"))
    if len(reports) == 1:
        return reports[0]
    return None


def _find_local_results_file(search_roots: list[Path], run_id: str) -> Path | None:
    candidates: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        patterns = [
            f"**/*{run_id}*.json",
            "**/results.json",
            "**/*results*.json",
        ]
        for pattern in patterns:
            for path in root.glob(pattern):
                if path.is_file():
                    candidates.append(path)
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p.stat().st_mtime, len(str(p))), reverse=True)
    for path in candidates:
        try:
            payload = _load_json(path)
        except Exception:
            continue
        if any(key in payload for key in ("resolved_ids", "submitted_ids", "completed_ids", "resolved")):
            return path
    return None


def _prediction_patch_stats(predictions_path: Path, instance_id: str | None) -> Dict[str, Any]:
    payload = _load_json(predictions_path)
    resolved_instance_id, row = _resolve_predictions_row(payload, instance_id)
    patch = str(row.get("model_patch") or "")
    patch_clean = patch.strip()
    return {
        "instance_id": resolved_instance_id,
        "patch_text": patch,
        "patch_generated": bool(patch_clean),
        "patch_char_count": len(patch),
        "patch_line_count": patch.count("\n") + (1 if patch else 0),
        "patch_sha256": hashlib.sha256(patch.encode("utf-8")).hexdigest(),
    }


def _docker_image_exists(image_name: str) -> bool:
    candidates = [str(image_name or "").strip()]
    if candidates[0].startswith("docker.io/"):
        candidates.append(candidates[0][len("docker.io/") :])
    for candidate in candidates:
        if not candidate:
            continue
        proc = subprocess.run(
            ["docker", "image", "inspect", candidate],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            env=os.environ.copy(),
        )
        if proc.returncode == 0:
            return True
    return False


def _resolve_local_instances_source() -> Path | None:
    for env_name in ("SWEAGENT_INSTANCES_PATH", "SWE_INSTANCES_PATH"):
        resolved = _normalize_local_path(os.environ.get(env_name))
        if resolved and Path(resolved).exists():
            return Path(resolved)
    return None


def _resolve_local_dataset_name(subset: str) -> str:
    source_path = _resolve_local_instances_source()
    if source_path is not None:
        return str(source_path)
    return _LOCAL_DATASET_NAME_MAP[subset]


def ensure_local_swebench_image(
    *,
    instance_id: str,
    output_dir: str | Path | None = None,
    subset: str | None = None,
    split: str | None = None,
    reuse_existing: bool = True,
) -> Dict[str, Any]:
    resolved_instance_id = str(instance_id or "").strip()
    eval_root = Path(output_dir).resolve() if output_dir else PROJECT_ROOT
    eval_root.mkdir(parents=True, exist_ok=True)
    report_path = eval_root / "prepare_images.json"
    resolved_subset = _resolve_subset(subset)
    resolved_split = _resolve_split(split)
    image_name = _expected_eval_image_name(resolved_instance_id, resolved_split)
    dataset_name = _resolve_local_dataset_name(resolved_subset)

    result: Dict[str, Any] = {
        "instance_id": resolved_instance_id,
        "subset": resolved_subset,
        "split": resolved_split,
        "dataset_name": dataset_name,
        "image_name": image_name,
        "image_exists_before": False,
        "image_exists_after": False,
        "prepared": False,
        "prepare_status": "not_started",
        "prepare_error": "",
        "prepare_stdout": "",
        "prepare_stderr": "",
        "prepare_exit_code": None,
        "evaluator_available": _has_local_swebench(),
    }

    if not resolved_instance_id:
        result["prepare_status"] = "missing_instance_id"
        _dump_json(report_path, result)
        return result

    result["image_exists_before"] = _docker_image_exists(image_name)
    if result["image_exists_before"]:
        result["image_exists_after"] = True
        result["prepared"] = True
        result["prepare_status"] = "already_present"
        _dump_json(report_path, result)
        return result

    if reuse_existing and report_path.exists():
        cached = _load_json(report_path)
        if (
            str(cached.get("instance_id") or "") == resolved_instance_id
            and str(cached.get("image_name") or "") == image_name
            and bool(cached.get("image_exists_after"))
        ):
            return cached

    if not result["evaluator_available"]:
        result["prepare_status"] = "swebench_missing"
        _dump_json(report_path, result)
        return result

    cmd = [
        sys.executable,
        "-m",
        "swebench.harness.prepare_images",
        "--dataset_name",
        dataset_name,
        "--split",
        resolved_split,
        "--instance_ids",
        resolved_instance_id,
        "--max_workers",
        os.getenv("SWEBENCH_LOCAL_MAX_WORKERS", "1"),
        "--tag",
        "latest",
        "--env_image_tag",
        "latest",
    ]
    namespace = _resolve_eval_image_prefix(resolved_split)
    if namespace:
        cmd.extend(["--namespace", namespace])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(eval_root),
        env=_official_swebench_env(),
    )
    result["prepare_exit_code"] = int(proc.returncode)
    result["prepare_stdout"] = _truncate_text(proc.stdout)
    result["prepare_stderr"] = _truncate_text(proc.stderr)
    result["image_exists_after"] = _docker_image_exists(image_name)
    result["prepared"] = bool(result["image_exists_after"])
    if proc.returncode == 0 and result["image_exists_after"]:
        result["prepare_status"] = "prepared"
    elif proc.returncode == 0:
        result["prepare_status"] = "prepared_but_image_missing"
        result["prepare_error"] = "prepare_images completed but expected docker image is still missing"
    else:
        result["prepare_status"] = "prepare_failed"
        result["prepare_error"] = f"prepare_images exited with code {proc.returncode}"

    _dump_json(report_path, result)
    return result


def evaluate_swe_patch(
    *,
    predictions_path: str | Path,
    instance_id: str | None = None,
    output_dir: str | Path | None = None,
    subset: str | None = None,
    split: str | None = None,
    reuse_existing: bool = True,
) -> Dict[str, Any]:
    predictions_path = Path(predictions_path).resolve()
    eval_root = Path(output_dir).resolve() if output_dir else predictions_path.parent.resolve()
    eval_root.mkdir(parents=True, exist_ok=True)
    eval_json_path = eval_root / "patch_eval.json"
    results_path = eval_root / "results.json"
    report_dir = eval_root / "sb-cli-reports"

    result: Dict[str, Any] = {
        "predictions_path": str(predictions_path),
        "eval_root": str(eval_root),
        "results_path": str(results_path),
        "report_dir": str(report_dir),
        "subset": _resolve_subset(subset),
        "split": _resolve_split(split),
        "eval_mode": _resolve_eval_mode(),
        "patch_generated": False,
        "patch_evaluated": False,
        "resolved_success": False,
        "completed": False,
        "submitted": False,
        "evaluation_status": "not_started",
        "evaluation_error": "",
        "evaluator_available": False,
        "evaluator_exit_code": None,
        "evaluator_stdout": "",
        "evaluator_stderr": "",
        "instance_id": str(instance_id or "").strip(),
    }

    if not predictions_path.exists():
        result["evaluation_status"] = "missing_predictions"
        _dump_json(eval_json_path, result)
        return result

    patch_stats = _prediction_patch_stats(predictions_path, result["instance_id"] or None)
    result.update({key: value for key, value in patch_stats.items() if key != "patch_text"})

    if reuse_existing and eval_json_path.exists():
        cached = _load_json(eval_json_path)
        if (
            str(cached.get("predictions_path") or "") == str(predictions_path)
            and str(cached.get("patch_sha256") or "") == str(result.get("patch_sha256") or "")
        ):
            return cached

    if not result["patch_generated"]:
        result["evaluation_status"] = "no_patch"
        _dump_json(eval_json_path, result)
        return result

    run_id = f"ase327_eval_{result['instance_id']}_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    eval_mode = result["eval_mode"]
    cmd: list[str]
    if eval_mode == "local":
        result["evaluator_available"] = _has_local_swebench()
        if not result["evaluator_available"]:
            result["evaluation_status"] = "swebench_missing"
            _dump_json(eval_json_path, result)
            return result
        subset_name = _resolve_local_dataset_name(result["subset"])
        result["dataset_name"] = subset_name
        cmd = [
            sys.executable,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name",
            subset_name,
            "--predictions_path",
            str(predictions_path),
            "--max_workers",
            os.getenv("SWEBENCH_LOCAL_MAX_WORKERS", "1"),
            "--run_id",
            run_id,
            "--instance_ids",
            result["instance_id"],
            "--namespace",
            "none",
            "--instance_image_tag",
            "latest",
            "--env_image_tag",
            "latest",
        ]
    else:
        result["evaluator_available"] = bool(shutil.which("sb-cli"))
        if not result["evaluator_available"]:
            result["evaluation_status"] = "sb_cli_missing"
            _dump_json(eval_json_path, result)
            return result
        subset_name = _SUBSET_MAP[result["subset"]]
        cmd = [
            "sb-cli",
            "submit",
            subset_name,
            result["split"],
            "--predictions_path",
            str(predictions_path),
            "--run_id",
            run_id,
            "--output_dir",
            str(report_dir),
        ]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(eval_root),
        env=_official_swebench_env() if eval_mode == "local" else os.environ.copy(),
    )
    result["evaluator_exit_code"] = int(proc.returncode)
    result["evaluator_stdout"] = _truncate_text(proc.stdout)
    result["evaluator_stderr"] = _truncate_text(proc.stderr)

    if proc.returncode != 0:
        result["evaluation_status"] = "local_eval_failed" if eval_mode == "local" else "sb_cli_failed"
        result["evaluation_error"] = f"{cmd[0]} exited with code {proc.returncode}"
        _dump_json(eval_json_path, result)
        return result

    if eval_mode == "local":
        report_path = _find_local_results_file(
            [
                eval_root,
                eval_root / "evaluation_results",
                eval_root / "logs" / "run_evaluation",
                PROJECT_ROOT / "evaluation_results",
                PROJECT_ROOT / "logs" / "run_evaluation",
            ],
            run_id,
        )
    else:
        report_path = _find_single_report(report_dir)

    if report_path is not None:
        try:
            shutil.copy2(report_path, results_path)
        except Exception:
            pass
        if not results_path.exists():
            results_path = report_path

    if not results_path.exists():
        result["evaluation_status"] = "missing_results"
        _dump_json(eval_json_path, result)
        return result

    try:
        results_payload = _load_json(results_path)
        result.update(_parse_results_payload(results_payload, result["instance_id"]))
        result["patch_evaluated"] = True
        result["evaluation_status"] = "evaluated"
    except Exception as exc:
        result["evaluation_status"] = "results_parse_error"
        result["evaluation_error"] = f"{type(exc).__name__}: {exc}"

    _dump_json(eval_json_path, result)
    return result
