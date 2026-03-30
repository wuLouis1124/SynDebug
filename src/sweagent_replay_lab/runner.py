from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import runpy
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .artifacts import (
    RunPaths,
    copy_trajectory_to_standard_name,
    find_latest_trajectory,
    get_run_paths,
    infer_resolved_from_trajectory,
    promote_attempt,
    write_json,
)
from .env import (
    EnvSettings,
    apply_env_context,
    default_batch_instance_args,
    enrich_sweagent_args_with_env,
    load_env_settings,
    normalize_instances_path,
)
from .inject import InjectionConfig
from .llm_cache import LLMRecorder, LLMReplaySource
from .patching import PatchContext, patch_llm_calls
from .utils import (
    ensure_dir,
    find_console_script_entry_point,
    tee_stdout_stderr,
    tokenize_args,
    utcnow_iso,
)


INSTANCE_FLAG_CANDIDATES = [
    "--instance_id",
    "--instance-id",
    "--instance",
]

SWEAGENT_SUBCOMMANDS = {
    "run",
    "run-batch",
    "run-replay",
    "traj-to-demo",
    "run-api",
    "merge-preds",
    "inspect",
    "inspector",
    "r",
    "b",
    "i",
    "I",
    "extract-pred",
    "compare-runs",
    "cr",
    "remove-unfinished",
    "ru",
    "quick-stats",
    "qs",
    "shell",
    "sh",
}


@dataclass
class AttemptResult:
    attempt_dir: Path
    instance_id: str
    exit_code: int | None
    exception: str | None
    trajectory_path: Path | None
    resolved: bool | None
    failure: bool
    failure_reason: str
    patch_ctx: PatchContext
    sweagent_module: str
    sweagent_argv: list[str]
    env_summary: dict[str, Any]
    start_ts: float
    end_ts: float


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def choose_sweagent_module() -> str:
    """
    Choose a module to run via runpy for SWE-agent.
    """
    entry = find_console_script_entry_point("sweagent")
    candidates: list[str] = []
    if entry:
        candidates.append(entry[0])
    candidates.extend(
        [
            "sweagent",
            "sweagent.__main__",
            "sweagent.run",
            "sweagent.cli",
            "sweagent.main",
        ]
    )
    for name in candidates:
        if importlib.util.find_spec(name) is not None:
            return name
    raise ModuleNotFoundError(
        "Could not find a runnable sweagent module. Install SWE-agent first."
    )


def _detect_instance_flag(module_name: str) -> str:
    """
    Best-effort detection of an instance-id flag from `--help` output.
    """
    help_out = io.StringIO()
    help_err = io.StringIO()
    argv_backup = sys.argv[:]
    cwd_backup = Path.cwd()
    try:
        sys.argv = ["sweagent", "--help"]
        with contextlib.redirect_stdout(help_out), contextlib.redirect_stderr(help_err):
            try:
                runpy.run_module(module_name, run_name="__main__")
            except SystemExit:
                pass
    except Exception:
        return INSTANCE_FLAG_CANDIDATES[0]
    finally:
        sys.argv = argv_backup
        os.chdir(cwd_backup)

    help_text = help_out.getvalue() + "\n" + help_err.getvalue()
    for flag in INSTANCE_FLAG_CANDIDATES:
        if flag in help_text:
            return flag
    return INSTANCE_FLAG_CANDIDATES[0]


def _has_instance_flag(tokens: list[str]) -> bool:
    lowered = [t.lower() for t in tokens]
    return any("instance" in t for t in lowered)


def _has_instances_config(tokens: list[str]) -> bool:
    source_flags = (
        "--instances.type",
        "--instances.path",
        "--instances.path_override",
        "--instances.subset",
    )
    lowered = [str(token).lower() for token in tokens]
    for token in lowered:
        for flag in source_flags:
            if token == flag or token.startswith(flag + "="):
                return True
    return False


def _strip_flag_with_value(tokens: list[str], flags: set[str]) -> list[str]:
    """
    Remove any occurrences of flags (and their following value) from token list.
    """
    cleaned: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        lowered = token.lower()
        if lowered in flags:
            i += 2
            continue
        if any(lowered.startswith(flag + "=") for flag in flags):
            i += 1
            continue
        cleaned.append(token)
        i += 1
    return cleaned


def _ensure_output_dir(tokens: list[str], output_dir: Path) -> list[str]:
    """
    Force a unique output_dir so replay does not skip existing trajectories.
    """
    flag_set = {"--output_dir", "--output-dir"}
    cleaned = _strip_flag_with_value(tokens, flag_set)
    cleaned.extend(["--output_dir", str(output_dir)])
    return cleaned




def _ensure_redo_existing(tokens: list[str]) -> list[str]:
    """
    For SWE-agent run-batch, we want to avoid early exit when a trajectory already exists.

    SWE-agent 1.1.0+ uses `redo_existing` for this (default False -> skip if traj exists).

    We only add it when we detect a run-batch style invocation. This is mainly used in
    replay mode so that branching replay is possible even when the original record run
    already produced a trajectory.
    """
    if not tokens:
        return tokens
    subcmd = tokens[0]
    if subcmd not in {"run-batch", "b"}:
        return tokens
    flag_set = {"--redo_existing", "--redo-existing"}
    cleaned = _strip_flag_with_value(tokens, flag_set)
    # pydantic-settings CLI (cli_implicit_flags=False) expects an explicit value.
    cleaned.extend(["--redo_existing", "True"])
    return cleaned


def _get_flag_value(tokens: list[str], flag: str) -> str | None:
    """Return the value for a `--flag value` style argument or `--flag=value`."""
    for i, token in enumerate(tokens):
        if token == flag:
            if i + 1 < len(tokens):
                return tokens[i + 1]
            return None
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def _set_flag_value(tokens: list[str], flag: str, value: str) -> list[str]:
    """
    Set/replace a flag value supporting both `--flag value` and `--flag=value`.

    If the flag is absent, append it in `--flag value` form.
    """
    out: list[str] = []
    i = 0
    replaced = False
    while i < len(tokens):
        token = tokens[i]
        if token == flag:
            # Replace next token as value (if any).
            out.append(flag)
            out.append(value)
            replaced = True
            i += 2
            continue
        if token.startswith(flag + "="):
            out.append(flag + "=" + value)
            replaced = True
            i += 1
            continue
        out.append(token)
        i += 1
    if not replaced:
        out.extend([flag, value])
    return out


def _infer_record_attempt_dir(run_paths: RunPaths, record_manifest: dict[str, Any]) -> Path | None:
    """
    Best-effort resolve the attempt directory that produced the record artifacts.

    This is used for replay when the recorded argv contains absolute paths that became
    stale after moving/renaming the project directory.
    """
    selected = str(record_manifest.get("selected_instance_id") or record_manifest.get("instance_id") or "").strip()
    attempt_history = record_manifest.get("attempt_history") or []

    attempt_idx: int | None = None
    if isinstance(attempt_history, list) and selected:
        for item in attempt_history:
            if not isinstance(item, dict):
                continue
            if str(item.get("instance_id", "")).strip() == selected:
                try:
                    attempt_idx = int(item.get("attempt_idx"))
                except Exception:
                    attempt_idx = None
                break

    if attempt_idx is None:
        attempt_idx = 1

    if selected:
        candidate = run_paths.record_attempts_dir / f"attempt_{attempt_idx:02d}_{selected}"
        if candidate.exists():
            return candidate

    return None


def _rebase_instances_path_for_replay(
    tokens: list[str],
    *,
    run_paths: RunPaths,
    record_manifest: dict[str, Any],
    attempt_dir: Path,
) -> list[str]:
    """
    Fix stale `--instances.path` (or `--instances.path_override`) in recorded argv.

    This situation commonly happens after users move/rename the project directory.
    We keep the record manifest immutable and patch argv only for the replay run.
    """
    flags = ["--instances.path", "--instances.path_override"]
    report: dict[str, Any] = {}
    updated = list(tokens)

    record_attempt_dir = _infer_record_attempt_dir(run_paths, record_manifest)

    for flag in flags:
        old_value = _get_flag_value(updated, flag)
        if not old_value:
            continue

        old_path = Path(old_value)
        if old_path.exists():
            continue

        new_path: Path | None = None

        # Strategy 1: Rebase by keeping the tail after `record_attempts/`.
        marker = "/record_attempts/"
        if marker in old_value:
            tail = old_value.split(marker, 1)[1]
            candidate = (run_paths.record_attempts_dir / tail).resolve()
            if candidate.exists():
                new_path = candidate

        # Strategy 2: Use the record attempt directory inferred from manifest history.
        if new_path is None and record_attempt_dir is not None:
            candidate = record_attempt_dir / "instances_augmented.jsonl"
            if candidate.exists():
                new_path = candidate

        # Strategy 3: Search under record_attempts_dir.
        if new_path is None:
            candidates = list(run_paths.record_attempts_dir.rglob("instances_augmented.jsonl"))
            if candidates:
                selected = str(record_manifest.get("selected_instance_id") or record_manifest.get("instance_id") or "")
                prefer = [p for p in candidates if selected and selected in str(p.parent)]
                if prefer:
                    use = prefer[0]
                else:
                    use = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]
                new_path = use

        report[flag] = {
            "old": old_value,
            "old_exists": False,
            "new": str(new_path) if new_path else None,
            "new_exists": bool(new_path and new_path.exists()),
        }

        if new_path and new_path.exists():
            updated = _set_flag_value(updated, flag, str(new_path))

    if report:
        write_json(attempt_dir / "argv_rebase.json", report)

    return updated


def _has_subcommand(tokens: list[str]) -> bool:
    if not tokens:
        return False
    head = tokens[0]
    return head in SWEAGENT_SUBCOMMANDS


def build_sweagent_argv(
    *,
    instance_id: str,
    sweagent_args: str | list[str] | None,
    instance_flag: str,
    env_settings: EnvSettings,
) -> list[str]:
    if isinstance(sweagent_args, list):
        tokens = list(sweagent_args)
    else:
        tokens = tokenize_args(sweagent_args)
    # SWE-agent 1.1.0+ expects a subcommand like "run". If none is provided,
    # we default to "run" so the next token is not misinterpreted as a command.
    if not _has_subcommand(tokens):
        default_subcmd = getattr(env_settings, "default_subcommand", "") or "run"
        tokens = [default_subcmd, *tokens]

    subcmd = tokens[0]
    instances_configured = _has_instances_config(tokens)

    # SWE-agent 1.1.0+ typically uses run-batch + --instances.* for SWE-bench.
    # If we are in run-batch (or defaulting to it) and instances are not set,
    # we auto-construct a minimal instance config.
    if not instances_configured:
        default_subcmd = getattr(env_settings, "default_subcommand", "")
        if subcmd == "run" and default_subcmd == "run-batch":
            tokens[0] = "run-batch"
            subcmd = "run-batch"
        if subcmd in {"run-batch", "b"}:
            tokens.extend(
                default_batch_instance_args(
                    instance_id=instance_id,
                    instances_type=getattr(env_settings, "instances_type", ""),
                    swebench_subset=getattr(env_settings, "swebench_subset", ""),
                    swebench_split=getattr(env_settings, "swebench_split", ""),
                    instances_path=getattr(env_settings, "instances_path", ""),
                )
            )
            instances_configured = True

    # If the caller provides a partial `--instances.*` config (common when copying
    # SWE-agent docs), SWE-agent will often default to split=dev. We prefer the
    # env default (test) unless the user explicitly set a split.
    if instances_configured and not _get_flag_value(tokens, "--instances.split"):
        inst_type = (_get_flag_value(tokens, "--instances.type") or "").strip()
        if inst_type in {"swe_bench", "huggingface"}:
            default_split = getattr(env_settings, "swebench_split", "").strip()
            if default_split:
                tokens.extend(["--instances.split", default_split])

    # Only fall back to legacy --instance_id style flags when we are not in
    # run-batch and no --instances.* configuration is present.
    if not instances_configured and not _has_instance_flag(tokens):
        tokens.extend([instance_flag, instance_id])
    return tokens


def _augment_instances_file_for_simple_batch(
    env_settings: EnvSettings, attempt_dir: Path
) -> EnvSettings:
    """
    SWE-agent's `InstancesFromFile(..., simple=True)` expects `SimpleBatchInstance` rows.

    When users export rows directly from SWE-bench parquet/JSON, they are not in
    `SimpleBatchInstance` format:

    - `image_name` is missing (and must point to the SWE-bench eval image).
    - `repo_name` is missing (must be "testbed" for SWE-bench images).
    - extra top-level fields are silently dropped by pydantic (`extra="ignore"`),
      unless moved under `extra_fields`.

    We defensively normalize these rows and point SWE-agent to the augmented file.
    """
    if env_settings.instances_type != "file" or not env_settings.instances_path:
        return env_settings

    src_path = Path(normalize_instances_path(env_settings.instances_path))
    if not src_path.exists():
        return replace(env_settings, instances_path=str(src_path))

    fallback_image = env_settings.default_image_name or "python:3.11"
    source_suffix = src_path.suffix.lower()
    source_requires_jsonl = source_suffix == ".parquet"
    keep_keys = {
        "image_name",
        "problem_statement",
        "instance_id",
        "repo_name",
        "base_commit",
        "extra_fields",
    }
    rows: list[dict[str, Any]] = []
    total = 0
    changed_rows = 0
    rows_with_set_eval_image = 0
    rows_with_set_fallback_image = 0
    rows_with_set_repo_name = 0
    rows_with_converted_legacy_id = 0
    rows_with_issue_images = 0
    moved_field_count = 0
    rows_with_sanitized_extra_fields = 0
    sanitized_extra_field_count = 0
    reserved_extra_field_keys = {"repo"}

    def _normalize_eval_image_reference(image: str) -> str:
        return str(image or "").strip().lower()

    def _prefer_local_eval_images() -> bool:
        return (
            str(os.environ.get("SWEAGENT_LOCAL_IMAGE_ONLY") or "").strip().lower() in {"1", "true", "yes", "on"}
            or str(os.environ.get("SWEAGENT_PREPARE_LOCAL_IMAGES") or "").strip().lower() in {"1", "true", "yes", "on"}
            or str(os.environ.get("SWEBENCH_EVAL_MODE") or "").strip().lower() == "local"
            or str(getattr(env_settings, "swebench_split", "") or "").strip().lower() == "dev"
        )

    def _swebench_eval_image_name(instance_id: str) -> str:
        normalized_instance_id = str(instance_id or "").strip().lower()
        image_name = f"sweb.eval.x86_64.{normalized_instance_id}:latest"
        image_prefix = str(os.environ.get("SWEAGENT_EVAL_IMAGE_PREFIX") or "").strip().rstrip("/")
        if image_prefix:
            image_name = f"sweb.eval.x86_64.{normalized_instance_id.replace('__', '_1776_')}:latest"
            return _normalize_eval_image_reference(f"{image_prefix}/{image_name}")
        if _prefer_local_eval_images():
            return _normalize_eval_image_reference(image_name)
        return _normalize_eval_image_reference(f"docker.io/swebench/{image_name}")

    def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
        try:
            import pyarrow.parquet as pq  # type: ignore

            table = pq.read_table(path)
            return table.to_pylist()
        except Exception:
            try:
                import pandas as pd  # type: ignore

                df = pd.read_parquet(path)
                return df.to_dict(orient="records")
            except Exception as exc:
                msg = (
                    "Failed to load parquet instances file. Install `pyarrow` (preferred) "
                    "or `pandas` to enable parquet conversion.\n"
                    f"path={path}\n"
                    f"error={repr(exc)}\n"
                )
                raise RuntimeError(msg) from exc

    def _iter_instance_rows(path: Path) -> list[dict[str, Any]] | Any:
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]
        if suffix in {".json", ".traj"}:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                return payload
            if isinstance(payload, dict) and isinstance(payload.get("instances"), list):
                return payload["instances"]
            return [payload]
        if suffix in {".yaml", ".yml"}:
            import yaml  # type: ignore

            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                return payload
            if isinstance(payload, dict) and isinstance(payload.get("instances"), list):
                return payload["instances"]
            return [payload]
        if suffix == ".parquet":
            return _read_parquet_rows(path)
        raise NotImplementedError(f"Unsupported instances file extension: {suffix}")

    try:
        instance_dicts = _iter_instance_rows(src_path)
        for row in instance_dicts:
            if not isinstance(row, dict):
                raise TypeError(
                    f"Instances file must contain dict rows. Got: {type(row)}"
                )
            total += 1
            row_changed = False

            # Legacy compatibility (swe-agent <= 1.0.1).
            if "instance_id" not in row and "id" in row:
                row["instance_id"] = row.pop("id")
                rows_with_converted_legacy_id += 1
                row_changed = True

            instance_id = str(row.get("instance_id") or "").strip()
            current_image = _normalize_eval_image_reference(row.get("image_name") or "")
            if current_image and current_image != row.get("image_name"):
                row["image_name"] = current_image
                row_changed = True

            # Prefer SWE-bench eval images when we can infer them from instance_id.
            expected_eval_image = _swebench_eval_image_name(instance_id) if instance_id else ""
            if expected_eval_image:
                if (
                    not current_image
                    or current_image.startswith("python:")
                    or current_image == fallback_image
                ):
                    if current_image != expected_eval_image:
                        row["image_name"] = expected_eval_image
                        rows_with_set_eval_image += 1
                        row_changed = True
            elif not current_image:
                row["image_name"] = fallback_image
                rows_with_set_fallback_image += 1
                row_changed = True

            if not str(row.get("repo_name") or "").strip():
                row["repo_name"] = "testbed"
                rows_with_set_repo_name += 1
                row_changed = True

            extra_fields: dict[str, Any]
            existing_extra_fields = row.get("extra_fields")
            if isinstance(existing_extra_fields, dict):
                extra_fields = dict(existing_extra_fields)
            elif existing_extra_fields is None:
                extra_fields = {}
            else:
                extra_fields = {"__raw_extra_fields__": existing_extra_fields}
                row_changed = True

            # Maintain swe-agent's multimodal compatibility if image assets exist.
            if "image_assets" in row and "issue_images" not in extra_fields:
                try:
                    assets_raw = row.get("image_assets")
                    assets = json.loads(assets_raw) if isinstance(assets_raw, str) else assets_raw
                    if isinstance(assets, dict) and "problem_statement" in assets:
                        extra_fields["issue_images"] = assets["problem_statement"]
                        rows_with_issue_images += 1
                        row_changed = True
                except Exception:
                    pass

            moved_this_row = 0
            for key in list(row.keys()):
                if key in keep_keys:
                    continue
                value = row.pop(key)
                if key not in extra_fields:
                    extra_fields[key] = value
                moved_this_row += 1
            if moved_this_row:
                moved_field_count += moved_this_row
                row_changed = True

            # Avoid collisions with swe-agent template format keys.
            # `_get_format_dict` already defines `repo=...`, so carrying `repo`
            # in problem-statement extra_fields causes:
            # TypeError: dict() got multiple values for keyword argument 'repo'
            sanitized_this_row = 0
            for key in list(extra_fields.keys()):
                if key not in reserved_extra_field_keys:
                    continue
                replacement = f"source_{key}"
                suffix = 1
                while replacement in extra_fields:
                    replacement = f"source_{key}_{suffix}"
                    suffix += 1
                extra_fields[replacement] = extra_fields.pop(key)
                sanitized_this_row += 1
            if sanitized_this_row:
                rows_with_sanitized_extra_fields += 1
                sanitized_extra_field_count += sanitized_this_row
                row_changed = True

            row["extra_fields"] = extra_fields

            if row_changed:
                changed_rows += 1
            rows.append(row)
    except Exception as exc:
        (attempt_dir / "instances_augmented_error.txt").write_text(
            f"Failed to normalize instances for SWE-agent simple batch.\npath={src_path}\nerror={repr(exc)}\n",
            encoding="utf-8",
        )
        raise

    if changed_rows == 0 and not source_requires_jsonl:
        return replace(env_settings, instances_path=str(src_path))

    out_path = (attempt_dir / "instances_augmented.jsonl").resolve()
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str))
            f.write("\n")

    write_json(
        attempt_dir / "instances_augmented_report.json",
        {
            "source_path": str(src_path),
            "source_suffix": source_suffix,
            "output_path": str(out_path),
            "total_rows": total,
            "changed_rows": changed_rows,
            "rows_with_set_eval_image": rows_with_set_eval_image,
            "rows_with_set_fallback_image": rows_with_set_fallback_image,
            "rows_with_set_repo_name": rows_with_set_repo_name,
            "rows_with_converted_legacy_id": rows_with_converted_legacy_id,
            "rows_with_issue_images": rows_with_issue_images,
            "moved_field_count": moved_field_count,
            "rows_with_sanitized_extra_fields": rows_with_sanitized_extra_fields,
            "sanitized_extra_field_count": sanitized_extra_field_count,
            "reserved_extra_field_keys": sorted(reserved_extra_field_keys),
            "fallback_image_name": fallback_image,
            "repo_name_default": "testbed",
            "swebench_eval_image_template": _swebench_eval_image_name("<instance_id>"),
            "keep_keys": sorted(keep_keys),
            "forced_jsonl_write": source_requires_jsonl,
        },
    )
    return replace(env_settings, instances_path=str(out_path))


def resolve_instance_sequence(
    *, instance_id: str, max_instances: int
) -> tuple[list[str], dict[str, Any]]:
    """
    Resolve a short sequence of instance ids starting from the provided one.

    We try to load a SWE-bench dataset to obtain the "next" instances. If that
    fails, we fall back to the single provided instance id.
    """
    instances_type = str(os.environ.get("SWEAGENT_INSTANCES_TYPE", "")).strip().lower()
    if instances_type == "file":
        return [instance_id], {"dataset": None, "used_dataset": False, "source": "local_file"}

    dataset_name = os.environ.get("SWE_BENCH_DATASET", "princeton-nlp/SWE-bench_Verified")
    meta: dict[str, Any] = {"dataset": dataset_name, "used_dataset": False}
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(dataset_name, split="test")
        ids = [str(x["instance_id"]) for x in ds if "instance_id" in x]
        if instance_id in ids:
            start = ids.index(instance_id)
            seq = ids[start : start + max_instances]
        else:
            seq = [instance_id] + ids[: max_instances - 1]
        meta["used_dataset"] = True
        meta["available_ids"] = len(ids)
        return seq[:max_instances], meta
    except Exception as exc:
        meta["dataset_error"] = repr(exc)
        return [instance_id], meta


def run_sweagent_in_process(
    *,
    module_name: str,
    argv_tokens: list[str],
    workdir: Path,
    stdout_log: Path,
    stderr_log: Path,
) -> tuple[int | None, str | None]:
    """
    Run SWE-agent via runpy in the current process with patched call sites.
    """
    ensure_dir(workdir)
    argv_backup = sys.argv[:]
    cwd_backup = Path.cwd()
    exit_code: int | None = None
    exception_text: str | None = None
    try:
        os.chdir(workdir)
        sys.argv = ["sweagent"] + argv_tokens
        with tee_stdout_stderr(stdout_log, stderr_log):
            try:
                runpy.run_module(module_name, run_name="__main__")
                exit_code = 0
            except SystemExit as exc:
                exit_code = int(exc.code) if isinstance(exc.code, int) else 0
            except Exception as exc:  # noqa: BLE001 - we log the exception text
                exit_code = 1
                exception_text = repr(exc)
                print(f"[sweagent-replay-lab] SWE-agent raised: {exception_text}", file=sys.stderr)
    finally:
        sys.argv = argv_backup
        os.chdir(cwd_backup)
    return exit_code, exception_text


def _attempt_manifest(result: AttemptResult, dataset_meta: dict[str, Any]) -> dict[str, Any]:
    ctx = result.patch_ctx
    return {
        "run_id": ctx.run_id,
        "mode": ctx.mode,
        "instance_id": result.instance_id,
        "sweagent_module": result.sweagent_module,
        "sweagent_argv": result.sweagent_argv,
        "env": result.env_summary,
        "start_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(result.start_ts)),
        "end_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(result.end_ts)),
        "exit_code": result.exit_code,
        "exception": result.exception,
        "trajectory_path": str(result.trajectory_path) if result.trajectory_path else None,
        "resolved": result.resolved,
        "failure": result.failure,
        "failure_reason": result.failure_reason,
        "llm_steps": ctx.step_idx,
        "temperature_overrides": ctx.temperature_overrides,
        "mismatches": ctx.mismatches,
        "injection_reports": ctx.injection_reports,
        "patched_targets": ctx.patched_targets,
        "dataset_meta": dataset_meta,
        "recorded_at": utcnow_iso(),
    }


def _determine_failure(resolved: bool | None, exit_code: int | None) -> tuple[bool, str]:
    if resolved is False:
        return True, "resolved_false"
    if resolved is True:
        return False, "resolved_true"
    if exit_code not in (None, 0):
        return True, f"exit_code_{exit_code}"
    # Degraded mode: we treat unknown resolution as failure so the prototype can
    # continue to replay. This is explicitly documented in the README.
    return True, "resolved_unknown_exit0"


def _collect_trajectory(run_paths: RunPaths, since_ts: float, dest_dir: Path) -> tuple[Path | None, bool | None]:
    try:
        traj_src = find_latest_trajectory(run_paths.run_root, since_ts=since_ts)
        traj_standard = copy_trajectory_to_standard_name(traj_src, dest_dir)
        resolved = infer_resolved_from_trajectory(traj_standard)
        return traj_standard, resolved
    except Exception as exc:
        (dest_dir / "trajectory_error.txt").write_text(
            f"Failed to locate trajectory: {repr(exc)}\n",
            encoding="utf-8",
        )
        return None, None


def _promote_record_attempt(attempt_dir: Path, record_dir: Path) -> None:
    promote_attempt(
        attempt_dir,
        record_dir,
        filenames=[
            "sweagent_stdout.log",
            "sweagent_stderr.log",
            "llm_record.jsonl",
            "llm_debug.log",
            "trajectory.json",
            "manifest.json",
        ],
    )


def _promote_replay_attempt(attempt_dir: Path, replay_dir: Path) -> None:
    promote_attempt(
        attempt_dir,
        replay_dir,
        filenames=[
            "sweagent_stdout.log",
            "sweagent_stderr.log",
            "llm_replay.jsonl",
            "llm_debug.log",
            "trajectory.json",
            "inject_report.json",
            "manifest.json",
        ],
    )


def _write_inject_report(ctx: PatchContext, attempt_dir: Path, inject_step: int) -> dict[str, Any]:
    report = {
        "run_id": ctx.run_id,
        "mode": ctx.mode,
        "inject_step": inject_step,
        "injection": {
            "inject_mode": ctx.injection.inject_mode,
            "inject_text": ctx.injection.inject_text,
            "rewrite_text": ctx.injection.rewrite_text,
            "interactive": ctx.injection.interactive,
        },
        "step_count": ctx.step_idx,
        "patched_targets": ctx.patched_targets,
        "temperature_overrides": ctx.temperature_overrides,
        "mismatches": ctx.mismatches,
        "injection_reports": ctx.injection_reports,
        "generated_at": utcnow_iso(),
    }
    write_json(attempt_dir / "inject_report.json", report)
    return report


def _preferred_targets_from_manifest(record_manifest: dict[str, Any]) -> list[str]:
    targets = []
    for item in record_manifest.get("patched_targets", []) or []:
        target = item.get("target") if isinstance(item, dict) else None
        if target:
            targets.append(str(target))
    return targets


def _clear_attempt_files(attempt_dir: Path, filenames: list[str]) -> None:
    ensure_dir(attempt_dir)
    for name in filenames:
        path = attempt_dir / name
        if path.exists() and path.is_file():
            path.unlink()


def record_run(
    *,
    run_id: str,
    instance_id: str,
    max_instances: int,
    sweagent_args: str | None,
) -> dict[str, Any]:
    run_paths = get_run_paths(run_id)
    env_settings = load_env_settings()
    # Important: apply environment overrides early so libraries like
    # huggingface_hub read mirror endpoints at import time.
    with apply_env_context(env_settings):
        module_name = choose_sweagent_module()
        instance_flag = _detect_instance_flag(module_name)

        sequence, dataset_meta = resolve_instance_sequence(
            instance_id=instance_id, max_instances=max_instances
        )

        attempt_history: list[dict[str, Any]] = []
        failure_result: AttemptResult | None = None

        for attempt_idx, inst_id in enumerate(sequence, start=1):
            attempt_dir = ensure_dir(
                run_paths.record_attempts_dir / f"attempt_{attempt_idx:02d}_{inst_id}"
            )
            _clear_attempt_files(
                attempt_dir,
                [
                    "sweagent_stdout.log",
                    "sweagent_stderr.log",
                    "llm_record.jsonl",
                    "llm_debug.log",
                    "trajectory.json",
                    "manifest.json",
                ],
            )
            env_for_attempt = _augment_instances_file_for_simple_batch(env_settings, attempt_dir)
            recorder = LLMRecorder(attempt_dir / "llm_record.jsonl")
            ctx = PatchContext(
                mode="record",
                run_id=run_id,
                mode_dir=attempt_dir,
                recorder=recorder,
                debug_log_path=attempt_dir / "llm_debug.log",
            )

            sweagent_args_tokens = enrich_sweagent_args_with_env(
                sweagent_args,
                default_model=env_for_attempt.default_model,
                api_base=env_for_attempt.base_url,
            )
            argv_tokens = build_sweagent_argv(
                instance_id=inst_id,
                sweagent_args=sweagent_args_tokens,
                instance_flag=instance_flag,
                env_settings=env_for_attempt,
            )
            stdout_log = attempt_dir / "sweagent_stdout.log"
            stderr_log = attempt_dir / "sweagent_stderr.log"

            start_ts = time.time()
            session = patch_llm_calls(ctx)
            try:
                exit_code, exc_text = run_sweagent_in_process(
                    module_name=module_name,
                    argv_tokens=argv_tokens,
                    workdir=attempt_dir,
                    stdout_log=stdout_log,
                    stderr_log=stderr_log,
                )
            finally:
                session.restore()
            end_ts = time.time()

            trajectory_path, resolved = _collect_trajectory(
                run_paths, since_ts=start_ts, dest_dir=attempt_dir
            )
            failure, failure_reason = _determine_failure(resolved, exit_code)

            result = AttemptResult(
                attempt_dir=attempt_dir,
                instance_id=inst_id,
                exit_code=exit_code,
                exception=exc_text,
                trajectory_path=trajectory_path,
                resolved=resolved,
                failure=failure,
                failure_reason=failure_reason,
                patch_ctx=ctx,
                sweagent_module=module_name,
                sweagent_argv=argv_tokens,
                env_summary=env_for_attempt.summary(),
                start_ts=start_ts,
                end_ts=end_ts,
            )
            manifest = _attempt_manifest(result, dataset_meta)
            write_json(attempt_dir / "manifest.json", manifest)
            attempt_history.append(
                {
                    "attempt_idx": attempt_idx,
                    "instance_id": inst_id,
                    "resolved": resolved,
                    "failure": failure,
                    "failure_reason": failure_reason,
                }
            )

            if failure:
                failure_result = result
                _promote_record_attempt(attempt_dir, run_paths.record_dir)
                break

        if not failure_result:
            # Promote the last attempt so the expected files still exist.
            last_attempt_dir = attempt_dir  # type: ignore[has-type]
            _promote_record_attempt(last_attempt_dir, run_paths.record_dir)
            failure_result = result  # type: ignore[has-type]

        final_manifest = _load_json(failure_result.attempt_dir / "manifest.json")
        final_manifest["attempt_history"] = attempt_history
        final_manifest["selected_instance_id"] = failure_result.instance_id
        final_manifest["max_instances"] = max_instances
        write_json(run_paths.record_dir / "manifest.json", final_manifest)
        return final_manifest


def replay_run(
    *,
    run_id: str,
    inject_step: int,
    inject_mode: str,
    inject_text: str,
    rewrite_text: str,
    interactive: bool,
) -> dict[str, Any]:
    run_paths = get_run_paths(run_id)
    env_settings = load_env_settings()
    record_manifest_path = run_paths.record_dir / "manifest.json"
    record_llm_path = run_paths.record_dir / "llm_record.jsonl"
    if not record_manifest_path.exists():
        raise FileNotFoundError(f"Missing record manifest: {record_manifest_path}")
    if not record_llm_path.exists():
        raise FileNotFoundError(f"Missing record LLM log: {record_llm_path}")

    # Apply environment overrides early for the same reason as record_run.
    with apply_env_context(env_settings):
        record_manifest = _load_json(record_manifest_path)
        instance_id = str(record_manifest["instance_id"])

        attempt_name = f"replay_step_{inject_step:02d}_{int(time.time())}"
        attempt_dir = ensure_dir(run_paths.replay_attempts_dir / attempt_name)
        _clear_attempt_files(
            attempt_dir,
            [
                "sweagent_stdout.log",
                "sweagent_stderr.log",
                "llm_replay.jsonl",
                "llm_debug.log",
                "trajectory.json",
                "inject_report.json",
                "manifest.json",
            ],
        )

        env_for_attempt = _augment_instances_file_for_simple_batch(env_settings, attempt_dir)
        sweagent_args_tokens = enrich_sweagent_args_with_env(
            record_manifest.get("sweagent_argv") or [],
            default_model=env_for_attempt.default_model,
            api_base=env_for_attempt.base_url,
        )
        sweagent_args_tokens = _rebase_instances_path_for_replay(
            sweagent_args_tokens,
            run_paths=run_paths,
            record_manifest=record_manifest,
            attempt_dir=attempt_dir,
        )
        sweagent_args_tokens = _ensure_output_dir(
            sweagent_args_tokens, attempt_dir / "sweagent_output"
        )
        sweagent_args_tokens = _ensure_redo_existing(sweagent_args_tokens)

        module_name = choose_sweagent_module()
        instance_flag = _detect_instance_flag(module_name)
        argv_tokens = build_sweagent_argv(
            instance_id=instance_id,
            sweagent_args=sweagent_args_tokens,
            instance_flag=instance_flag,
            env_settings=env_for_attempt,
        )

        recorder = LLMRecorder(attempt_dir / "llm_replay.jsonl")
        replay_source = LLMReplaySource(record_llm_path)
        preferred_targets = _preferred_targets_from_manifest(record_manifest)
        ctx = PatchContext(
            mode="replay",
            run_id=run_id,
            mode_dir=attempt_dir,
            recorder=recorder,
            injection_dir=run_paths.replay_dir,
            inject_step=inject_step,
            injection=InjectionConfig(
                inject_mode=inject_mode,
                inject_text=inject_text,
                rewrite_text=rewrite_text,
                interactive=interactive,
            ),
            replay_source=replay_source,
            debug_log_path=attempt_dir / "llm_debug.log",
        )

        stdout_log = attempt_dir / "sweagent_stdout.log"
        stderr_log = attempt_dir / "sweagent_stderr.log"
        start_ts = time.time()
        session = patch_llm_calls(ctx, preferred_targets=preferred_targets)
        try:
            exit_code, exc_text = run_sweagent_in_process(
                module_name=module_name,
                argv_tokens=argv_tokens,
                workdir=attempt_dir,
                stdout_log=stdout_log,
                stderr_log=stderr_log,
            )
        finally:
            session.restore()
        end_ts = time.time()

        trajectory_path, resolved = _collect_trajectory(
            run_paths, since_ts=start_ts, dest_dir=attempt_dir
        )
        failure, failure_reason = _determine_failure(resolved, exit_code)

        inject_report = _write_inject_report(ctx, attempt_dir, inject_step)

        result = AttemptResult(
            attempt_dir=attempt_dir,
            instance_id=instance_id,
            exit_code=exit_code,
            exception=exc_text,
            trajectory_path=trajectory_path,
            resolved=resolved,
            failure=failure,
            failure_reason=failure_reason,
            patch_ctx=ctx,
            sweagent_module=module_name,
            sweagent_argv=argv_tokens,
            env_summary=env_for_attempt.summary(),
            start_ts=start_ts,
            end_ts=end_ts,
        )
        manifest = _attempt_manifest(
            result, dataset_meta={"replay_from": str(record_manifest_path)}
        )
        manifest["inject_step"] = inject_step
        manifest["inject_report"] = inject_report
        manifest["record_manifest"] = record_manifest
        write_json(attempt_dir / "manifest.json", manifest)

        _promote_replay_attempt(attempt_dir, run_paths.replay_dir)
        # Ensure replay manifest includes inject metadata.
        final_manifest = _load_json(attempt_dir / "manifest.json")
        write_json(run_paths.replay_dir / "manifest.json", final_manifest)
        return final_manifest
