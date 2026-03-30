from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import litellm
from openai import APITimeoutError
import torch.multiprocessing as mp

from auto_search_main import auto_search_process, get_task_instruction
from plugins import LocationToolsRequirement
from plugins.location_tools.repo_ops.repo_ops import reset_current_issue, set_current_issue
from util.cost_analysis import calc_cost
from util.process_output import get_loc_results_from_raw_outputs, merge_sample_locations
from util.prompts.prompt import PromptManager
from util.prompts.pipelines import auto_search_prompt as auto_search
from util.model_runtime import resolve_litellm_model_name
from util.runtime import function_calling

from .chief_adapter import build_chief_compatible_log
from .eval import DEFAULT_SUCCESS_GATE_METRIC, evaluate_instance_output, extract_metric_view, retarget_eval_result
from .history import build_runtime_semantic_history
from .mp_utils import get_best_mp_context
from .path_utils import relativize_payload

logger = logging.getLogger(__name__)


@dataclass
class RecordConfig:
    model: str
    output_root: str
    num_samples: int = 1
    max_attempt_num: int = 1
    timeout: int = 900
    use_function_calling: bool = True
    simple_desc: bool = True
    use_example: bool = False
    ranking_method: str = "mrr"
    eval_k: int = 5
    success_gate_metric: str = DEFAULT_SUCCESS_GATE_METRIC
    overwrite: bool = False


def _safe_cost(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    try:
        return float(calc_cost(model_name, prompt_tokens, completion_tokens))
    except Exception:
        return 0.0


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(relativize_payload(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return _load_json(path)
    except Exception:
        return None


def _is_record_result_complete(result: dict[str, Any] | None) -> bool:
    if not isinstance(result, dict):
        return False
    return str(result.get("status") or "").strip() in {"ok", "empty_output"}


def _prepare_output_paths(output_root: Path, instance_id: str) -> dict[str, Path]:
    sample_dir = (output_root / instance_id).resolve()
    record_dir = (sample_dir / "record").resolve()
    record_dir.mkdir(parents=True, exist_ok=True)
    return {
        "sample_dir": sample_dir,
        "record_dir": record_dir,
        "record_output": record_dir / "locagent_record_output.json",
        "record_traj": record_dir / "locagent_record_traj.json",
        "runtime_history": record_dir / "runtime_semantic_history.json",
        "chief_input": record_dir / "chief_compatible_history.json",
        "eval": record_dir / "locagent_eval.json",
        "record_result": record_dir / "record_result.json",
    }


def _build_record_result_payload(
    *,
    instance_id: str,
    config: RecordConfig,
    paths: dict[str, Path],
    raw_output_loc: list[str],
    loc_trajs: dict[str, Any],
    usage_summary: dict[str, Any],
    eval_result: dict[str, Any],
    runtime_history: dict[str, Any],
    chief_input: dict[str, Any],
    errors: list[str],
) -> dict[str, Any]:
    return {
        "instance_id": instance_id,
        "status": "ok" if raw_output_loc else "empty_output",
        "baseline_success": bool(eval_result.get("success_gate")),
        "success_gate_metric": config.success_gate_metric,
        "eval_metrics": extract_metric_view(eval_result),
        "num_samples_requested": int(config.num_samples),
        "num_samples_completed": len(raw_output_loc),
        "num_trajs": len(loc_trajs.get("trajs", [])),
        "record_output_file": str(paths["record_output"]),
        "record_traj_file": str(paths["record_traj"]),
        "runtime_semantic_history_file": str(paths["runtime_history"]),
        "chief_compatible_history_file": str(paths["chief_input"]),
        "eval_file": str(paths["eval"]),
        "errors": errors,
        "usage": usage_summary,
        "record_time_seconds": sum(
            float(traj.get("time", 0.0) or 0.0) for traj in loc_trajs.get("trajs", [])
        ),
        "runtime_semantic_history_steps": len(runtime_history.get("history", [])),
        "chief_compatible_history_steps": len(chief_input.get("history", [])),
        "config": asdict(config),
    }


def _resume_record_from_artifacts(
    *,
    instance: dict[str, Any],
    config: RecordConfig,
    paths: dict[str, Path],
) -> dict[str, Any] | None:
    old_result = _load_optional_json(paths["record_result"])
    if not _is_record_result_complete(old_result):
        return None

    if not paths["record_output"].exists() or not paths["record_traj"].exists():
        return None

    record_output = _load_json(paths["record_output"])
    loc_trajs = _load_json(paths["record_traj"])
    old_result = old_result or {}
    eval_result = _load_optional_json(paths["eval"])
    if eval_result is None:
        eval_result = evaluate_instance_output(
            instance=instance,
            output_payload=record_output,
            k=config.eval_k,
            success_gate_metric=config.success_gate_metric,
        )
    else:
        eval_result = retarget_eval_result(
            eval_result,
            success_gate_metric=config.success_gate_metric,
        )
    _write_json(paths["eval"], eval_result)

    runtime_history = _load_optional_json(paths["runtime_history"])
    if runtime_history is None:
        runtime_history = build_runtime_semantic_history(
            instance=instance,
            record_output=record_output,
            traj_payload=loc_trajs,
            output_path=paths["runtime_history"],
        )

    chief_input = _load_optional_json(paths["chief_input"])
    if chief_input is None:
        chief_input = build_chief_compatible_log(
            instance=instance,
            record_output=record_output,
            traj_payload=loc_trajs,
            output_path=paths["chief_input"],
        )

    usage_summary = record_output.get("usage") if isinstance(record_output.get("usage"), dict) else {}
    result = _build_record_result_payload(
        instance_id=str(instance["instance_id"]),
        config=config,
        paths=paths,
        raw_output_loc=record_output.get("raw_output_loc") or [],
        loc_trajs=loc_trajs,
        usage_summary=usage_summary,
        eval_result=eval_result,
        runtime_history=runtime_history,
        chief_input=chief_input,
        errors=list(old_result.get("errors") or []),
    )
    _write_json(paths["record_result"], result)
    return result


def _run_single_attempt(instance: dict[str, Any], config: RecordConfig) -> tuple[str, dict[str, Any]]:
    resolved_model = resolve_litellm_model_name(config.model)
    prompt_manager = PromptManager(
        prompt_dir=os.path.join(os.path.dirname(__file__), "..", "util", "prompts"),
        agent_skills_docs=LocationToolsRequirement.documentation,
    )
    if config.use_function_calling:
        system_prompt = function_calling.SYSTEM_PROMPT
    else:
        system_prompt = prompt_manager.system_message

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    if config.use_example:
        messages.append({"role": "user", "content": prompt_manager.initial_user_message})
    messages.append(
        {
            "role": "user",
            "content": get_task_instruction(instance, include_pr=True, include_hint=True),
        }
    )

    ctx = get_best_mp_context("fork")
    manager = ctx.Manager()
    result_queue = manager.Queue()
    tools = None
    if config.use_function_calling:
        tools = function_calling.get_tools(
            codeact_enable_search_keyword=True,
            codeact_enable_search_entity=True,
            codeact_enable_tree_structure_traverser=True,
            simple_desc=config.simple_desc,
        )
    process = ctx.Process(
        target=auto_search_process,
        kwargs={
            "result_queue": result_queue,
            "model_name": resolved_model,
            "messages": messages,
            "fake_user_msg": auto_search.FAKE_USER_MSG_FOR_LOC,
            "temp": 1,
            "tools": tools,
            "use_function_calling": config.use_function_calling,
        },
    )
    process.start()
    process.join(timeout=config.timeout)
    if process.is_alive():
        process.terminate()
        process.join()
        raise TimeoutError(f"{instance['instance_id']} localization timed out after {config.timeout}s")

    if result_queue.empty():
        raise RuntimeError(f"{instance['instance_id']} localization returned no result")
    result = result_queue.get()
    manager.shutdown()

    if isinstance(result, dict) and result.get("error"):
        if result.get("type") == "BadRequestError":
            raise litellm.BadRequestError(
                result["error"],
                resolved_model,
                resolved_model.split("/")[0],
            )
        raise RuntimeError(str(result["error"]))

    loc_result, _, traj_data = result
    if not loc_result:
        raise RuntimeError(f"{instance['instance_id']} localization returned empty final output")
    return str(loc_result), traj_data


def record_instance(instance: dict[str, Any], config: RecordConfig) -> dict[str, Any]:
    instance_id = str(instance["instance_id"])
    output_root = Path(config.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    paths = _prepare_output_paths(output_root, instance_id)

    if not config.overwrite:
        resumed = _resume_record_from_artifacts(instance=instance, config=config, paths=paths)
        if resumed is not None:
            return resumed

    raw_output_loc: list[str] = []
    loc_trajs = {"trajs": []}
    total_prompt_tokens = 0
    total_completion_tokens = 0
    errors: list[str] = []

    set_current_issue(instance_data=instance, rank=0)
    try:
        for _ in range(int(config.num_samples)):
            attempts_left = int(config.max_attempt_num)
            while attempts_left > 0:
                loc_start = time.time()
                try:
                    loc_result, traj_data = _run_single_attempt(instance, config)
                except litellm.BadRequestError as exc:
                    errors.append(f"BadRequestError: {exc}")
                    attempts_left -= 1
                    continue
                except APITimeoutError as exc:
                    errors.append(f"APITimeoutError: {exc}")
                    attempts_left -= 1
                    continue
                except TimeoutError as exc:
                    errors.append(f"TimeoutError: {exc}")
                    attempts_left -= 1
                    continue
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
                    attempts_left -= 1
                    continue

                traj_data["time"] = max(0.0, time.time() - loc_start)
                usage = traj_data.get("usage") or {}
                total_prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                total_completion_tokens += int(usage.get("completion_tokens", 0) or 0)
                loc_trajs["trajs"].append(traj_data)
                raw_output_loc.append(loc_result)
                break

        merged_files: list[str] = []
        merged_modules: list[str] = []
        merged_entities: list[str] = []
        all_found_files: list[list[str]] = []
        all_found_modules: list[list[str]] = []
        all_found_entities: list[list[str]] = []

        if raw_output_loc:
            all_found_files, all_found_modules, all_found_entities = get_loc_results_from_raw_outputs(
                instance_id,
                raw_output_loc,
            )
            merged_files, merged_modules, merged_entities = merge_sample_locations(
                all_found_files,
                all_found_modules,
                all_found_entities,
                ranking_method=config.ranking_method,
            )

        usage_summary = {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "cost($)": round(_safe_cost(config.model, total_prompt_tokens, total_completion_tokens), 5),
        }
        record_output = {
            "instance_id": instance_id,
            "found_files": merged_files,
            "found_modules": merged_modules,
            "found_entities": merged_entities,
            "multi_sample_found_files": all_found_files,
            "multi_sample_found_modules": all_found_modules,
            "multi_sample_found_entities": all_found_entities,
            "raw_output_loc": raw_output_loc,
            "usage": usage_summary,
            "meta_data": {
                "repo": instance.get("repo"),
                "base_commit": instance.get("base_commit"),
                "problem_statement": instance.get("problem_statement"),
                "patch": instance.get("patch"),
                "edit_functions": instance.get("edit_functions"),
            },
        }
        eval_result = evaluate_instance_output(
            instance=instance,
            output_payload=record_output,
            k=config.eval_k,
            success_gate_metric=config.success_gate_metric,
        )
        runtime_history = build_runtime_semantic_history(
            instance=instance,
            record_output=record_output,
            traj_payload=loc_trajs,
            output_path=paths["runtime_history"],
        )
        chief_input = build_chief_compatible_log(
            instance=instance,
            record_output=record_output,
            traj_payload=loc_trajs,
            output_path=paths["chief_input"],
        )

        _write_json(paths["record_output"], record_output)
        _write_json(paths["record_traj"], loc_trajs)
        _write_json(paths["eval"], eval_result)

        result = _build_record_result_payload(
            instance_id=instance_id,
            config=config,
            paths=paths,
            raw_output_loc=raw_output_loc,
            loc_trajs=loc_trajs,
            usage_summary=usage_summary,
            eval_result=eval_result,
            runtime_history=runtime_history,
            chief_input=chief_input,
            errors=errors,
        )
        _write_json(paths["record_result"], result)
        return result
    finally:
        reset_current_issue()
