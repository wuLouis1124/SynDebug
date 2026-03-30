from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CHIEF_SWE_RUNTIME_RUNNER = PROJECT_ROOT / "src" / "syndebug" / "chief" / "chief_swe_runtime_runner.py"

from syndebug.chief.path_config import CHIEF_SWE_ROOT, CHIEF_SWE_SRC, SWE_AGENT_ROOT, ensure_project_sys_paths

ensure_project_sys_paths()

from m1_runtime_debugger.env import load_project_dotenv
from syndebug.chief.swe_patch_eval import ensure_local_swebench_image, evaluate_swe_patch
from syndebug.chief.swe_history_adapter import build_swe_semantic_log

load_project_dotenv(override=False)


def _load_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _model_tag(model: str | None) -> str:
    return (model or os.getenv("CHIEF_MODEL") or os.getenv("OPENAI_MODEL") or "model").replace("/", "-")


def swe_runs_root() -> Path:
    raw = str(os.getenv("CHIEF_SWE_RUNS_ROOT") or "").strip()
    if raw:
        return Path(raw).resolve()
    subset = str(os.getenv("SWEAGENT_SWEBENCH_SUBSET") or "verified").strip().lower()
    if subset == "verified":
        return (CHIEF_SWE_ROOT / "runs_verified").resolve()
    return (CHIEF_SWE_ROOT / "runs").resolve()


def get_swe_run_paths(run_id: str) -> Dict[str, Path]:
    run_root = (swe_runs_root() / run_id).resolve()
    return {
        "run_root": run_root,
        "record_dir": run_root / "record",
        "replay_dir": run_root / "replay",
        "record_attempts_dir": run_root / "record_attempts",
        "replay_attempts_dir": run_root / "replay_attempts",
    }


def default_output_root(run_id: str) -> Path:
    raw = str(os.getenv("SWE_LOG_ROOT") or "").strip()
    if raw:
        return (Path(raw).resolve() / run_id).resolve()
    subset = str(os.getenv("SWEAGENT_SWEBENCH_SUBSET") or "verified").strip().lower()
    if subset == "verified":
        return (PROJECT_ROOT / "logs" / "swe_verified" / run_id).resolve()
    return (PROJECT_ROOT / "logs" / "swe" / run_id).resolve()


def _preferred_swe_temperature(model_name: str | None) -> str | None:
    name = str(model_name or "").strip().lower()
    if "gpt-5" in name:
        return "1.0"
    return None


def _preferred_swe_step_limit() -> str:
    raw = str(os.getenv("SWEAGENT_MAX_STEPS") or os.getenv("SWEAGENT_REPLAY_MAX_STEPS") or "200").strip()
    try:
        value = int(raw)
    except Exception:
        value = 200
    return str(max(1, value))


def _preferred_swe_config_path() -> str:
    override = str(os.getenv("SWEAGENT_CHIEF_CONFIG") or "").strip()
    if override:
        return str(Path(override).resolve())
    return str((SWE_AGENT_ROOT / "config" / "chief_swe_benchmark_like.yaml").resolve())


def _swe_python_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("SWEAGENT_MAX_STEPS", _preferred_swe_step_limit())
    parts = [str(CHIEF_SWE_SRC), str(SWE_AGENT_ROOT)]
    current = env.get("PYTHONPATH", "").strip()
    if current:
        parts.append(current)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["PATH"] = _with_docker_shim(env.get("PATH", ""))
    base_url = str(env.get("SWE_BASE_URL") or env.get("OPENAI_BASE_URL") or "").strip()
    default_model = (
        str(env.get("SWEAGENT_REPLAY_DEFAULT_MODEL") or "").strip()
        or str(env.get("SWE_MODEL") or "").strip()
        or str(env.get("OPENAI_MODEL") or "").strip()
    )
    if default_model:
        normalized_model = _normalize_litellm_model_name(default_model, base_url)
        env["SWEAGENT_REPLAY_DEFAULT_MODEL"] = normalized_model
        preferred_temperature = _preferred_swe_temperature(normalized_model)
        if preferred_temperature is not None:
            env.setdefault("SWEAGENT_REPLAY_FORCE_TEMPERATURE", preferred_temperature)
    return env


def _normalize_litellm_model_name(model_name: str, api_base: str | None = None) -> str:
    model_name = str(model_name or "").strip()
    if not model_name:
        return model_name
    if "/" in model_name:
        return model_name
    if str(api_base or "").strip():
        return f"openai/{model_name}"
    return model_name


def _strip_flag_with_value(tokens: List[str], flags: set[str]) -> List[str]:
    cleaned: List[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        lowered = token.lower()
        if lowered in flags:
            index += 2
            continue
        if any(lowered.startswith(flag + "=") for flag in flags):
            index += 1
            continue
        cleaned.append(token)
        index += 1
    return cleaned


def _augment_sweagent_args(sweagent_args: str | None, *, api_base: str | None, default_model: str | None) -> str | None:
    tokens = shlex.split(sweagent_args) if sweagent_args else []
    tokens = _strip_flag_with_value(tokens, {"--agent.model.temperature"})
    tokens = _strip_flag_with_value(tokens, {"--agent.model.per_instance_call_limit"})

    model_flags = {
        "--agent.model.name",
        "--model",
        "--model_name",
        "--model-name",
    }
    parse_flag = "--agent.tools.parse_function.type"
    config_flag = "--config"

    idx = 0
    has_parse_function = False
    has_config = False
    while idx < len(tokens):
        token = tokens[idx]
        if token == parse_flag:
            has_parse_function = True
        if token == config_flag or token.startswith(config_flag + "="):
            has_config = True
        if token in model_flags and idx + 1 < len(tokens):
            tokens[idx + 1] = _normalize_litellm_model_name(tokens[idx + 1], api_base)
            idx += 2
            continue
        idx += 1

    if default_model and not any(token in model_flags for token in tokens):
        tokens.extend(["--agent.model.name", _normalize_litellm_model_name(default_model, api_base)])

    if not has_parse_function:
        tokens.extend([parse_flag, "thought_action"])

    preferred_temperature = _preferred_swe_temperature(default_model)
    if preferred_temperature is not None:
        tokens.extend(["--agent.model.temperature", preferred_temperature])
    tokens.extend(["--agent.model.per_instance_call_limit", _preferred_swe_step_limit()])
    if not has_config:
        tokens.extend([config_flag, _preferred_swe_config_path()])

    if not tokens:
        return None
    return " ".join(shlex.quote(token) for token in tokens)


def _augment_record_sweagent_args(
    sweagent_args: str | None,
    *,
    output_dir: Path,
    instance_id: str,
) -> str | None:
    tokens = shlex.split(sweagent_args) if sweagent_args else []
    tokens = _strip_flag_with_value(tokens, {"--output_dir", "--output-dir"})
    tokens = _strip_flag_with_value(tokens, {"--redo_existing", "--redo-existing"})
    tokens = _strip_flag_with_value(tokens, {"--agent.model.top_p"})
    tokens = _strip_flag_with_value(
        tokens,
        {"--instances.deployment.python_standalone_dir"},
    )
    tokens = _strip_flag_with_value(tokens, {"--instances.type"})
    tokens = _strip_flag_with_value(tokens, {"--instances.path", "--instances.path_override"})
    tokens = _strip_flag_with_value(tokens, {"--instances.filter"})
    tokens = _strip_flag_with_value(tokens, {"--instances.slice"})
    tokens.extend(
        [
            "--output_dir",
            str(output_dir),
            "--redo_existing",
            "True",
            "--agent.model.top_p",
            "null",
            "--instances.deployment.python_standalone_dir",
            "",
        ]
    )
    return " ".join(shlex.quote(token) for token in tokens)


def _docker_candidates() -> List[Path]:
    explicit = str(os.getenv("SYNDEBUG_DOCKER_BIN") or os.getenv("DOCKER_BIN") or "").strip()
    if explicit:
        return [Path(explicit)]
    return []


def _with_docker_shim(path_value: str) -> str:
    if shutil.which("docker", path=path_value):
        return path_value

    docker_target = next((path for path in _docker_candidates() if path.exists()), None)
    if docker_target is None:
        return path_value

    shim_dir = (PROJECT_ROOT / "logs" / "swe" / "_bin").resolve()
    shim_dir.mkdir(parents=True, exist_ok=True)
    docker_shim = shim_dir / "docker"
    docker_compose_target = docker_target.with_name("docker-compose.exe")
    docker_compose_shim = shim_dir / "docker-compose"

    docker_shim.write_text(
        "#!/usr/bin/env bash\n"
        f"exec '{str(docker_target)}' \"$@\"\n",
        encoding="utf-8",
    )
    docker_shim.chmod(0o755)

    if docker_compose_target.exists():
        docker_compose_shim.write_text(
            "#!/usr/bin/env bash\n"
            f"exec '{str(docker_compose_target)}' \"$@\"\n",
            encoding="utf-8",
        )
        docker_compose_shim.chmod(0o755)

    return str(shim_dir) + (os.pathsep + path_value if path_value else "")


def _record_ready(paths: Dict[str, Path]) -> bool:
    needed = [
        paths["record_dir"] / "manifest.json",
        paths["record_dir"] / "llm_record.jsonl",
        paths["record_dir"] / "trajectory.json",
    ]
    return all(path.exists() for path in needed)


def _current_swe_dataset_signature() -> Dict[str, str]:
    return {
        "instances_type": str(os.getenv("SWEAGENT_INSTANCES_TYPE") or "file").strip().lower() or "file",
        "swebench_subset": str(os.getenv("SWEAGENT_SWEBENCH_SUBSET") or "verified").strip().lower() or "verified",
        "swebench_split": str(os.getenv("SWEAGENT_SWEBENCH_SPLIT") or "test").strip().lower() or "test",
        "dataset_name": str(os.getenv("SWE_BENCH_DATASET") or "").strip(),
    }


def _record_matches_current_dataset(paths: Dict[str, Path]) -> bool:
    manifest_path = paths["record_dir"] / "manifest.json"
    if not manifest_path.exists():
        return False
    try:
        manifest = _load_json(manifest_path)
    except Exception:
        return False
    env_payload = manifest.get("env")
    if not isinstance(env_payload, dict):
        return False
    current = _current_swe_dataset_signature()
    recorded = {
        "instances_type": str(env_payload.get("instances_type") or "").strip().lower(),
        "swebench_subset": str(env_payload.get("swebench_subset") or "").strip().lower(),
        "swebench_split": str(env_payload.get("swebench_split") or "").strip().lower(),
        "dataset_name": str(env_payload.get("dataset_name") or "").strip(),
    }
    if not recorded["instances_type"]:
        return False
    return all(recorded.get(key, "") == current.get(key, "") for key in current)


def _ensure_docker_access(env: Dict[str, str]) -> None:
    probe = subprocess.run(
        ["docker", "version"],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if probe.returncode == 0:
        return
    detail = (probe.stderr or probe.stdout or "").strip()
    raise RuntimeError(
        "Docker is not usable from the SWE pipeline environment."
        + (f" detail={detail}" if detail else "")
    )


def _latest_attempt_stdout(paths: Dict[str, Path]) -> Path | None:
    attempts_dir = paths["record_attempts_dir"]
    if not attempts_dir.exists():
        return None
    candidates = sorted(attempts_dir.glob("attempt_*/*stdout*.log"))
    if not candidates:
        candidates = sorted(attempts_dir.glob("attempt_*/sweagent_stdout.log"))
    return candidates[-1] if candidates else None


def _record_failure_detail(paths: Dict[str, Path]) -> str:
    details: List[str] = []
    manifest_path = paths["record_dir"] / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = _load_json(manifest_path)
            failure_reason = str(manifest.get("failure_reason") or "").strip()
            exception = str(manifest.get("exception") or "").strip()
            if failure_reason:
                details.append(f"failure_reason={failure_reason}")
            if exception:
                details.append(f"exception={exception}")
        except Exception:
            pass

    stdout_path = paths["record_dir"] / "sweagent_stdout.log"
    if not stdout_path.exists():
        stdout_path = _latest_attempt_stdout(paths) or stdout_path
    if stdout_path.exists():
        try:
            text = stdout_path.read_text(encoding="utf-8", errors="ignore")
            for marker in [
                "subprocess.CalledProcessError",
                "docker build",
                "LLM Provider NOT provided",
                "BadRequestError",
                "No module named",
                "FileNotFoundError",
            ]:
                if marker in text:
                    details.append(f"log_marker={marker}")
                    break
        except Exception:
            pass
    return "; ".join(details)


def _should_retry_record(paths: Dict[str, Path]) -> bool:
    detail = _record_failure_detail(paths)
    if not detail:
        return False
    markers = [
        "log_marker=docker build",
        "log_marker=subprocess.CalledProcessError",
        "failure_reason=resolved_unknown_exit0",
    ]
    return any(marker in detail for marker in markers)


def _mirror_tree(src_dir: Path, dst_dir: Path, *, names: List[str] | None = None) -> Dict[str, str]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: Dict[str, str] = {}
    if names is None:
        candidates = [path.name for path in src_dir.iterdir()] if src_dir.exists() else []
    else:
        candidates = names
    for name in candidates:
        src = src_dir / name
        if not src.exists():
            continue
        dst = dst_dir / name
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        copied[name] = str(dst)
    return copied


def mirror_swe_record_artifacts(run_id: str, *, output_root: str | Path | None = None) -> Dict[str, str]:
    paths = get_swe_run_paths(run_id)
    output_root = Path(output_root).resolve() if output_root else default_output_root(run_id)
    substrate_root = output_root / "substrate"
    copied: Dict[str, str] = {}
    copied.update(_mirror_tree(paths["record_dir"], substrate_root / "record"))
    if paths["record_attempts_dir"].exists():
        copied.update(_mirror_tree(paths["record_attempts_dir"], substrate_root / "record_attempts"))
    return copied


def _pick_record_attempt_dir(run_id: str, selected_instance_id: str) -> Path | None:
    paths = get_swe_run_paths(run_id)
    matches = sorted(paths["record_attempts_dir"].glob(f"attempt_*_{selected_instance_id}"))
    for match in matches:
        if match.is_dir():
            return match
    all_attempts = sorted(paths["record_attempts_dir"].glob("attempt_*"))
    return all_attempts[-1] if all_attempts else None


def _instance_row_from_attempt(attempt_dir: Path, selected_instance_id: str) -> Dict[str, Any]:
    instances_path = attempt_dir / "instances_augmented.jsonl"
    if not instances_path.exists():
        return {}
    for row in _load_jsonl(instances_path):
        if str(row.get("instance_id") or "").strip() == selected_instance_id:
            return row
    return {}


def load_swe_record_context(run_id: str) -> Dict[str, Any]:
    paths = get_swe_run_paths(run_id)
    manifest_path = paths["record_dir"] / "manifest.json"
    if not manifest_path.exists():
        return {"question": "", "ground_truth": "", "instance_row": {}, "manifest": {}}
    manifest = _load_json(manifest_path)
    selected_instance_id = str(manifest.get("selected_instance_id") or manifest.get("instance_id") or "").strip()
    attempt_dir = _pick_record_attempt_dir(run_id, selected_instance_id) if selected_instance_id else None
    instance_row = _instance_row_from_attempt(attempt_dir, selected_instance_id) if attempt_dir else {}
    question = str(instance_row.get("problem_statement") or selected_instance_id or "").strip()
    return {
        "question": question,
        "ground_truth": "",
        "instance_row": instance_row,
        "manifest": manifest,
        "selected_instance_id": selected_instance_id,
        "record_attempt_dir": str(attempt_dir) if attempt_dir else None,
    }


def _evaluate_record_patch(
    *,
    run_id: str,
    instance_id: str,
    paths: Dict[str, Path],
    manifest: Dict[str, Any],
    reuse_existing: bool = True,
) -> Dict[str, Any]:
    selected_instance_id = str(manifest.get("selected_instance_id") or manifest.get("instance_id") or instance_id).strip()
    predictions_path = paths["run_root"] / "record_live_output" / selected_instance_id / "preds.json"
    return evaluate_swe_patch(
        predictions_path=predictions_path,
        instance_id=selected_instance_id or instance_id,
        output_dir=paths["record_dir"],
        reuse_existing=reuse_existing,
    )


def derive_swe_run_artifacts(run_id: str) -> Dict[str, Path]:
    paths = get_swe_run_paths(run_id)
    if not _record_ready(paths):
        missing = [
            str(path)
            for path in [
                paths["record_dir"] / "manifest.json",
                paths["record_dir"] / "llm_record.jsonl",
                paths["record_dir"] / "trajectory.json",
            ]
            if not path.exists()
        ]
        raise FileNotFoundError(f"Missing SWE record artifacts for run {run_id}: {missing}")
    return {
        "run_root": paths["run_root"],
        "record_dir": paths["record_dir"],
        "replay_dir": paths["replay_dir"],
        "record_manifest": paths["record_dir"] / "manifest.json",
        "record_llm": paths["record_dir"] / "llm_record.jsonl",
        "record_trajectory": paths["record_dir"] / "trajectory.json",
    }


def load_chief_result(result_jsonl: str | Path) -> Dict[str, Any]:
    rows = _load_jsonl(result_jsonl)
    for row in rows:
        if isinstance(row, dict) and row.get("final_pred"):
            return row
    raise RuntimeError(f"No successful CHIEF result row found in {result_jsonl}")


def locate_result_jsonl(results_dir: str | Path, model: str | None = None) -> Path:
    results_dir = Path(results_dir)
    model_tag = _model_tag(model)
    exact = sorted(results_dir.glob(f"results_CHIEF_{model_tag}_SWE_SEMANTIC_HISTORY.jsonl"))
    if exact:
        return exact[0]
    matches = sorted(results_dir.glob("results_CHIEF_*_SWE_SEMANTIC_HISTORY.jsonl"))
    if not matches:
        raise FileNotFoundError(f"No SWE CHIEF result jsonl found under {results_dir}")
    return matches[0]


def run_swe_record(*, run_id: str, instance_id: str, max_instances: int = 5, sweagent_args: str | None = None, reuse_existing: bool = True) -> Dict[str, Any]:
    paths = get_swe_run_paths(run_id)
    if reuse_existing and _record_ready(paths) and _record_matches_current_dataset(paths):
        manifest = _load_json(paths["record_dir"] / "manifest.json")
        patch_eval = _evaluate_record_patch(
            run_id=run_id,
            instance_id=instance_id,
            paths=paths,
            manifest=manifest,
            reuse_existing=True,
        )
        mirrored = mirror_swe_record_artifacts(run_id)
        return {
            "run_id": run_id,
            "run_root": paths["run_root"],
            "record_dir": paths["record_dir"],
            "manifest": manifest,
            "patch_generated": bool(patch_eval.get("patch_generated")),
            "patch_evaluated": bool(patch_eval.get("patch_evaluated")),
            "resolved_success": bool(patch_eval.get("resolved_success")),
            "evaluation_status": patch_eval.get("evaluation_status"),
            "patch_eval": patch_eval,
            "reused": True,
            "mirrored": mirrored,
        }

    env = _swe_python_env()
    _ensure_docker_access(env)
    should_prepare_local_image = (
        str(os.getenv("SWEAGENT_PREPARE_LOCAL_IMAGES") or "").strip().lower() in {"1", "true", "yes", "on"}
        or str(os.getenv("SWEAGENT_SWEBENCH_SPLIT") or "").strip().lower() == "dev"
        or str(os.getenv("SWEBENCH_EVAL_MODE") or "").strip().lower() == "local"
    )
    if should_prepare_local_image:
        prepare_result = ensure_local_swebench_image(
            instance_id=instance_id,
            output_dir=paths["record_dir"],
            reuse_existing=reuse_existing,
        )
        if not bool(prepare_result.get("prepared")):
            raise RuntimeError(
                f"Failed to prepare local SWE-bench image for {instance_id}. "
                f"status={prepare_result.get('prepare_status')} "
                f"error={prepare_result.get('prepare_error')}"
            )
    record_output_dir = paths["run_root"] / "record_live_output" / instance_id
    sweagent_args = _augment_record_sweagent_args(
        sweagent_args,
        output_dir=record_output_dir,
        instance_id=instance_id,
    )
    sweagent_args = _augment_sweagent_args(
        sweagent_args,
        api_base=env.get("SWE_BASE_URL") or env.get("OPENAI_BASE_URL"),
        default_model=env.get("SWEAGENT_REPLAY_DEFAULT_MODEL"),
    )
    cmd = [
        sys.executable,
        "-m",
        "sweagent_replay_lab",
        "record",
        "--run_id",
        run_id,
        "--instance_id",
        instance_id,
        "--max_instances",
        str(int(max_instances)),
    ]
    if sweagent_args:
        cmd.extend(["--sweagent_args", sweagent_args])

    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT), env=env)
    if not _record_ready(paths) and _should_retry_record(paths):
        subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT), env=env)
    if not _record_ready(paths):
        detail = _record_failure_detail(paths)
        error_path = paths["record_dir"] / "error.json"
        if error_path.exists() and not detail:
            try:
                payload = _load_json(error_path)
                detail = str(payload.get("error") or "").strip()
            except Exception:
                detail = error_path.read_text(encoding="utf-8", errors="ignore")[:500]
        raise RuntimeError(
            f"SWE record for run {run_id} did not produce canonical artifacts."
            + (f" last_error={detail}" if detail else "")
        )
    manifest = _load_json(paths["record_dir"] / "manifest.json")
    patch_eval = _evaluate_record_patch(
        run_id=run_id,
        instance_id=instance_id,
        paths=paths,
        manifest=manifest,
        reuse_existing=False,
    )
    mirrored = mirror_swe_record_artifacts(run_id)
    return {
        "run_id": run_id,
        "run_root": paths["run_root"],
        "record_dir": paths["record_dir"],
        "manifest": manifest,
        "patch_generated": bool(patch_eval.get("patch_generated")),
        "patch_evaluated": bool(patch_eval.get("patch_evaluated")),
        "resolved_success": bool(patch_eval.get("resolved_success")),
        "evaluation_status": patch_eval.get("evaluation_status"),
        "patch_eval": patch_eval,
        "reused": False,
        "mirrored": mirrored,
    }


def run_chief_analysis_from_swe_run(*, run_id: str, model: str | None = None, results_dir: str | Path | None = None, out_tag: str | None = None, reuse_existing: bool = True) -> Dict[str, Any]:
    artifacts = derive_swe_run_artifacts(run_id)
    output_root = Path(results_dir).resolve() if results_dir else (default_output_root(run_id) / "chief").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    out_tag = out_tag or run_id
    sample_dir = output_root / out_tag
    sample_dir.mkdir(parents=True, exist_ok=True)

    model_tag = _model_tag(model)
    result_jsonl = sample_dir / f"results_CHIEF_{model_tag}_SWE_SEMANTIC_HISTORY.jsonl"
    runtime_history_input = sample_dir / "_inputs" / "swe_semantic_history.json"
    alignment_output = sample_dir / "_inputs" / "swe_step_alignment.json"

    if reuse_existing and result_jsonl.exists() and runtime_history_input.exists() and alignment_output.exists():
        return {
            "results_dir": sample_dir,
            "result_jsonl": result_jsonl,
            "result": load_chief_result(result_jsonl),
            "reused": True,
            "runtime_history": runtime_history_input,
            "alignment_path": alignment_output,
        }

    context = load_swe_record_context(run_id)
    build_swe_semantic_log(
        llm_log_path=artifacts["record_llm"],
        trajectory_path=artifacts["record_trajectory"],
        output_path=runtime_history_input,
        alignment_output_path=alignment_output,
        question=context.get("question") or "",
        ground_truth=context.get("ground_truth") or "",
    )

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")

    cmd = [
        sys.executable,
        str(CHIEF_SWE_RUNTIME_RUNNER),
        "--runtime_history",
        str(runtime_history_input),
        "--results_root",
        str(output_root),
        "--out_tag",
        out_tag,
        "--max_history_steps",
        os.getenv("CHIEF_SWE_MAX_HISTORY_STEPS", "0"),
    ]
    if model:
        cmd.extend(["--model", model])
    if os.getenv("CHIEF_DISABLE_COMPACTION", "").strip().lower() in {"1", "true", "yes", "on"}:
        cmd.append("--disable_compaction")

    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT), env=env)
    return {
        "results_dir": sample_dir,
        "result_jsonl": result_jsonl,
        "result": load_chief_result(result_jsonl),
        "reused": False,
        "runtime_history": runtime_history_input,
        "alignment_path": alignment_output,
    }
