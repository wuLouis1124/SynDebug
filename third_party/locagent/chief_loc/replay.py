from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import litellm
from openai import APITimeoutError
import torch.multiprocessing as mp

from auto_search_main import auto_search_process
from plugins import LocationToolsRequirement
from plugins.location_tools.repo_ops.repo_ops import reset_current_issue, set_current_issue
from util.cost_analysis import calc_cost
from util.model_runtime import resolve_litellm_model_name
from util.prompts.prompt import PromptManager
from util.prompts.pipelines import auto_search_prompt as auto_search
from util.runtime import function_calling

from .chief_adapter import build_chief_compatible_log
from .eval import (
    DEFAULT_SUCCESS_GATE_METRIC,
    evaluate_instance_output,
    evaluate_predictions,
    extract_metric_view,
    retarget_eval_result,
)
from .history import build_runtime_semantic_history
from .mp_utils import get_best_mp_context
from .path_utils import relativize_payload


@dataclass
class ReplayConfig:
    output_root: str
    round_name: str = "round_00"
    static_dir: str | None = None
    replay_output_dir: str | None = None
    model: str | None = None
    timeout: int = 900
    max_attempt_num: int = 1
    use_function_calling: bool = True
    simple_desc: bool = True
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
    return _load_json(path)


def _prepare_replay_paths(
    sample_dir: Path,
    round_name: str,
    replay_output_dir: str | Path | None = None,
) -> dict[str, Path]:
    replay_dir = (
        Path(replay_output_dir).resolve()
        if replay_output_dir is not None
        else (sample_dir / "replay" / round_name).resolve()
    )
    replay_dir.mkdir(parents=True, exist_ok=True)
    return {
        "replay_dir": replay_dir,
        "replay_input": replay_dir / "replay_input.json",
        "replay_output": replay_dir / "replay_output.json",
        "replay_traj": replay_dir / "replay_traj.json",
        "runtime_history": replay_dir / "runtime_semantic_history.json",
        "chief_input": replay_dir / "chief_compatible_history.json",
        "replay_eval": replay_dir / "replay_eval.json",
        "replay_result": replay_dir / "replay_result.json",
    }


def _build_replay_result_payload(
    *,
    instance_id: str,
    config: ReplayConfig,
    paths: dict[str, Path],
    raw_output_loc: list[str],
    loc_trajs: dict[str, Any],
    usage_summary: dict[str, Any],
    replay_eval: dict[str, Any],
    runtime_history: dict[str, Any],
    chief_input: dict[str, Any],
    errors: list[str],
    selected_step: int,
    selected_message: int | None,
) -> dict[str, Any]:
    return {
        "instance_id": instance_id,
        "status": "ok" if raw_output_loc else "empty_output",
        "replay_success": bool(replay_eval.get("success_gate")),
        "success_gate_metric": config.success_gate_metric,
        "eval_metrics": extract_metric_view(replay_eval),
        "selected_primary_step": selected_step,
        "selected_primary_message": selected_message,
        "num_samples_completed": len(raw_output_loc),
        "num_trajs": len(loc_trajs.get("trajs", [])),
        "replay_input_file": str(paths["replay_input"]),
        "replay_output_file": str(paths["replay_output"]),
        "replay_traj_file": str(paths["replay_traj"]),
        "runtime_semantic_history_file": str(paths["runtime_history"]),
        "chief_compatible_history_file": str(paths["chief_input"]),
        "replay_eval_file": str(paths["replay_eval"]),
        "errors": errors,
        "usage": usage_summary,
        "replay_time_seconds": sum(float(traj.get("time", 0.0) or 0.0) for traj in loc_trajs.get("trajs", [])),
        "runtime_semantic_history_steps": len(runtime_history.get("history", [])),
        "chief_compatible_history_steps": len(chief_input.get("history", [])),
        "config": asdict(config),
    }


def _build_injection_message(plan: dict[str, Any]) -> dict[str, Any]:
    dbg_json = plan.get("dbg_edit_as_input_json")
    if isinstance(dbg_json, dict):
        content = str(dbg_json.get("content") or "").strip()
        role = str(dbg_json.get("role") or dbg_json.get("source") or "user").strip() or "user"
        if content:
            return {"role": role, "content": content}
    content = str(plan.get("dbg_edit_as_input_text") or plan.get("replace_input_text") or "").strip()
    if not content:
        raise ValueError("Injection plan does not contain editable input text")
    return {"role": "user", "content": content}


def _reconstruct_instance(record_output: dict[str, Any]) -> dict[str, Any]:
    meta = record_output.get("meta_data") or {}
    return {
        "instance_id": record_output.get("instance_id"),
        "repo": meta.get("repo"),
        "base_commit": meta.get("base_commit"),
        "problem_statement": meta.get("problem_statement"),
        "patch": meta.get("patch"),
        "edit_functions": meta.get("edit_functions"),
    }


def _load_replay_context(record_dir: Path, static_dir: str | Path | None = None) -> dict[str, Any]:
    sample_dir = record_dir.parent
    record_output = _load_json(record_dir / "locagent_record_output.json")
    record_traj = _load_json(record_dir / "locagent_record_traj.json")
    record_result = _load_json(record_dir / "record_result.json")
    chief_static_dir = (
        Path(static_dir).resolve() if static_dir is not None else (sample_dir / "chief_static").resolve()
    )
    final_pred_path = chief_static_dir / "final_pred.json"
    if not final_pred_path.exists():
        raise FileNotFoundError(f"Missing CHIEF final prediction: {final_pred_path}")
    final_pred = _load_json(final_pred_path)
    candidate_set_path = chief_static_dir / "candidate_set.json"
    candidate_set = _load_json(candidate_set_path) if candidate_set_path.exists() else {}
    return {
        "sample_dir": sample_dir,
        "chief_static_dir": chief_static_dir,
        "record_output": record_output,
        "record_traj": record_traj,
        "record_result": record_result,
        "final_pred": final_pred,
        "candidate_set": candidate_set,
    }


def _select_target(final_pred: dict[str, Any], candidate_set: dict[str, Any]) -> tuple[int, int | None, dict[str, Any]]:
    selected_step = final_pred.get("selected_primary_step")
    selected_message = final_pred.get("selected_primary_message")
    plans = final_pred.get("injection_plans") or []
    if not isinstance(plans, list) or not plans:
        raise ValueError("Missing injection_plans in final_pred")
    plan = plans[0]
    if not isinstance(plan, dict):
        raise ValueError("Invalid primary injection plan")

    if selected_message is None:
        selected_message = plan.get("message")
    if selected_step is None:
        selected_step = plan.get("step_id")

    if selected_message is None and isinstance(candidate_set, dict):
        for item in candidate_set.get("candidate_error_steps") or []:
            if not isinstance(item, dict):
                continue
            if item.get("step_id") == selected_step:
                selected_message = item.get("message")
                break

    try:
        step_id = int(selected_step)
    except Exception as exc:
        raise ValueError(f"Invalid selected_primary_step: {selected_step}") from exc

    message_idx = None if selected_message is None else int(selected_message)
    return step_id, message_idx, plan


def _resolve_replay_eval(
    *,
    paths: dict[str, Path],
    replay_output: dict[str, Any],
    record_eval_path: Path,
    success_gate_metric: str,
    eval_k: int,
) -> dict[str, Any]:
    existing_eval = _load_optional_json(paths["replay_eval"])
    if existing_eval is not None:
        updated = retarget_eval_result(existing_eval, success_gate_metric=success_gate_metric)
        _write_json(paths["replay_eval"], updated)
        return updated

    record_eval = _load_optional_json(record_eval_path) or {}
    ground_truth = record_eval.get("ground_truth") or {}
    result = evaluate_predictions(
        found_files=replay_output.get("found_files"),
        found_modules=replay_output.get("found_modules"),
        found_entities=replay_output.get("found_entities"),
        ground_truth=ground_truth,
        k=eval_k,
        success_gate_metric=success_gate_metric,
    )
    result["instance_id"] = replay_output.get("instance_id")
    result["ground_truth"] = ground_truth
    _write_json(paths["replay_eval"], result)
    return result


def _resume_replay_from_artifacts(
    *,
    record_path: Path,
    paths: dict[str, Path],
    record_output: dict[str, Any],
    record_result: dict[str, Any],
    selected_step: int,
    selected_message: int | None,
    success_gate_metric: str,
    eval_k: int,
    config: ReplayConfig,
) -> dict[str, Any] | None:
    if not paths["replay_output"].exists() or not paths["replay_traj"].exists():
        return None

    replay_output = _load_json(paths["replay_output"])
    loc_trajs = _load_json(paths["replay_traj"])
    old_result = _load_optional_json(paths["replay_result"]) or {}
    replay_eval = _resolve_replay_eval(
        paths=paths,
        replay_output=replay_output,
        record_eval_path=record_path / "locagent_eval.json",
        success_gate_metric=success_gate_metric,
        eval_k=eval_k,
    )
    instance = _reconstruct_instance(record_output)
    runtime_history = _load_optional_json(paths["runtime_history"])
    if runtime_history is None:
        runtime_history = build_runtime_semantic_history(
            instance=instance,
            record_output=replay_output,
            traj_payload=loc_trajs,
            output_path=paths["runtime_history"],
        )
    chief_input = _load_optional_json(paths["chief_input"])
    if chief_input is None:
        chief_input = build_chief_compatible_log(
            instance=instance,
            record_output=replay_output,
            traj_payload=loc_trajs,
            output_path=paths["chief_input"],
        )
    usage_summary = replay_output.get("usage") if isinstance(replay_output.get("usage"), dict) else {}
    resumed_config = ReplayConfig(
        output_root=config.output_root,
        round_name=config.round_name,
        static_dir=config.static_dir,
        replay_output_dir=config.replay_output_dir,
        model=config.model or str((record_result.get("config") or {}).get("model") or "").strip() or None,
        timeout=config.timeout,
        max_attempt_num=config.max_attempt_num,
        use_function_calling=config.use_function_calling,
        simple_desc=config.simple_desc,
        ranking_method=config.ranking_method,
        eval_k=eval_k,
        success_gate_metric=success_gate_metric,
        overwrite=config.overwrite,
    )
    result = _build_replay_result_payload(
        instance_id=str(replay_output.get("instance_id") or record_output.get("instance_id")),
        config=resumed_config,
        paths=paths,
        raw_output_loc=replay_output.get("raw_output_loc") or [],
        loc_trajs=loc_trajs,
        usage_summary=usage_summary,
        replay_eval=replay_eval,
        runtime_history=runtime_history,
        chief_input=chief_input,
        errors=list(old_result.get("errors") or []),
        selected_step=selected_step,
        selected_message=selected_message,
    )
    _write_json(paths["replay_result"], result)
    return result


def _run_replay_attempt(
    *,
    model_name: str,
    messages: list[dict[str, Any]],
    use_function_calling: bool,
    simple_desc: bool,
    timeout: int,
) -> tuple[str, dict[str, Any]]:
    ctx = get_best_mp_context("fork")
    manager = ctx.Manager()
    result_queue = manager.Queue()
    tools = None
    if use_function_calling:
        tools = function_calling.get_tools(
            codeact_enable_search_keyword=True,
            codeact_enable_search_entity=True,
            codeact_enable_tree_structure_traverser=True,
            simple_desc=simple_desc,
        )
    process = ctx.Process(
        target=auto_search_process,
        kwargs={
            "result_queue": result_queue,
            "model_name": model_name,
            "messages": messages,
            "traj_data": {
                "messages": [dict(message) for message in messages],
                "tools": tools,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            },
            "fake_user_msg": auto_search.FAKE_USER_MSG_FOR_LOC,
            "temp": 1,
            "tools": tools,
            "use_function_calling": use_function_calling,
        },
    )

    try:
        process.start()
        process.join(timeout=timeout)
        if process.is_alive():
            process.terminate()
            process.join()
            raise TimeoutError(f"Replay timed out after {timeout}s")
        if result_queue.empty():
            raise RuntimeError("Replay returned no result")
        result = result_queue.get()
    finally:
        manager.shutdown()

    if isinstance(result, dict) and result.get("error"):
        if result.get("type") == "BadRequestError":
            raise litellm.BadRequestError(result["error"], model_name, model_name.split("/")[0])
        raise RuntimeError(str(result["error"]))

    loc_result, _, traj_data = result
    if not loc_result:
        raise RuntimeError("Replay returned empty final output")
    return str(loc_result), traj_data


def replay_instance(record_dir: str | Path, config: ReplayConfig) -> dict[str, Any]:
    record_path = Path(record_dir).resolve()
    if not record_path.exists():
        raise FileNotFoundError(f"Missing record dir: {record_path}")

    ctx = _load_replay_context(record_path, static_dir=config.static_dir)
    sample_dir = ctx["sample_dir"]
    paths = _prepare_replay_paths(sample_dir, config.round_name, replay_output_dir=config.replay_output_dir)

    record_output = ctx["record_output"]
    record_traj = ctx["record_traj"]
    record_result = ctx["record_result"]
    final_pred = ctx["final_pred"]
    candidate_set = ctx["candidate_set"]
    instance = _reconstruct_instance(record_output)

    model_name = config.model or str((record_result.get("config") or {}).get("model") or "").strip() or None
    if not model_name:
        raise RuntimeError("Replay model is not configured")
    model_name = resolve_litellm_model_name(model_name)

    use_function_calling = bool((record_result.get("config") or {}).get("use_function_calling", config.use_function_calling))
    simple_desc = bool((record_result.get("config") or {}).get("simple_desc", config.simple_desc))
    ranking_method = str((record_result.get("config") or {}).get("ranking_method") or config.ranking_method)
    eval_k = int((record_result.get("config") or {}).get("eval_k") or config.eval_k)
    success_gate_metric = str(config.success_gate_metric or (record_result.get("config") or {}).get("success_gate_metric") or DEFAULT_SUCCESS_GATE_METRIC)

    primary_traj = ((record_traj.get("trajs") or [None])[0]) if isinstance(record_traj.get("trajs"), list) else None
    if not isinstance(primary_traj, dict):
        raise RuntimeError("Missing primary record trajectory")
    original_messages = primary_traj.get("messages") or []
    if not isinstance(original_messages, list):
        raise RuntimeError("Invalid primary record messages")

    selected_step, selected_message, plan = _select_target(final_pred, candidate_set)
    if selected_message is None:
        raise RuntimeError("Missing selected_primary_message for replay")
    if not (0 <= selected_message < len(original_messages)):
        raise IndexError(f"Selected message {selected_message} out of range")

    if not config.overwrite:
        resumed = _resume_replay_from_artifacts(
            record_path=record_path,
            paths=paths,
            record_output=record_output,
            record_result=record_result,
            selected_step=selected_step,
            selected_message=selected_message,
            success_gate_metric=success_gate_metric,
            eval_k=eval_k,
            config=config,
        )
        if resumed is not None:
            return resumed

    injection_message = _build_injection_message(plan)
    replay_messages = [dict(message) for message in original_messages[:selected_message]]
    replay_messages.append(injection_message)

    replay_input = {
        "instance_id": instance.get("instance_id"),
        "selected_primary_step": selected_step,
        "selected_primary_message": selected_message,
        "original_message_count": len(original_messages),
        "replay_prefix_message_count": len(replay_messages),
        "truncated_suffix_message_count": len(original_messages) - selected_message,
        "injection_plan": plan,
        "injection_message": injection_message,
        "config": asdict(config),
    }
    _write_json(paths["replay_input"], replay_input)

    set_current_issue(instance_data=instance, rank=0)
    try:
        errors: list[str] = []
        raw_output_loc: list[str] = []
        loc_trajs = {"trajs": []}
        total_prompt_tokens = 0
        total_completion_tokens = 0

        attempts_left = int(config.max_attempt_num)
        while attempts_left > 0:
            replay_start = time.time()
            try:
                loc_result, traj_data = _run_replay_attempt(
                    model_name=model_name,
                    messages=replay_messages,
                    use_function_calling=use_function_calling,
                    simple_desc=simple_desc,
                    timeout=config.timeout,
                )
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

            traj_data["time"] = max(0.0, time.time() - replay_start)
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
            from util.process_output import get_loc_results_from_raw_outputs, merge_sample_locations

            all_found_files, all_found_modules, all_found_entities = get_loc_results_from_raw_outputs(
                str(instance["instance_id"]),
                raw_output_loc,
            )
            merged_files, merged_modules, merged_entities = merge_sample_locations(
                all_found_files,
                all_found_modules,
                all_found_entities,
                ranking_method=ranking_method,
            )

        usage_summary = {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "cost($)": round(_safe_cost(model_name, total_prompt_tokens, total_completion_tokens), 5),
        }
        replay_output = {
            "instance_id": instance.get("instance_id"),
            "found_files": merged_files,
            "found_modules": merged_modules,
            "found_entities": merged_entities,
            "multi_sample_found_files": all_found_files,
            "multi_sample_found_modules": all_found_modules,
            "multi_sample_found_entities": all_found_entities,
            "raw_output_loc": raw_output_loc,
            "usage": usage_summary,
            "meta_data": dict(record_output.get("meta_data") or {}),
        }

        replay_eval = evaluate_instance_output(
            instance=instance,
            output_payload=replay_output,
            k=eval_k,
            success_gate_metric=success_gate_metric,
        )
        runtime_history = build_runtime_semantic_history(
            instance=instance,
            record_output=replay_output,
            traj_payload=loc_trajs,
            output_path=paths["runtime_history"],
        )
        chief_input = build_chief_compatible_log(
            instance=instance,
            record_output=replay_output,
            traj_payload=loc_trajs,
            output_path=paths["chief_input"],
        )
        _write_json(paths["replay_output"], replay_output)
        _write_json(paths["replay_traj"], loc_trajs)
        _write_json(paths["replay_eval"], replay_eval)

        result = _build_replay_result_payload(
            instance_id=str(instance.get("instance_id")),
            config=ReplayConfig(
                output_root=config.output_root,
                round_name=config.round_name,
                static_dir=config.static_dir,
                replay_output_dir=config.replay_output_dir,
                model=model_name,
                timeout=config.timeout,
                max_attempt_num=config.max_attempt_num,
                use_function_calling=use_function_calling,
                simple_desc=simple_desc,
                ranking_method=ranking_method,
                eval_k=eval_k,
                success_gate_metric=success_gate_metric,
                overwrite=config.overwrite,
            ),
            paths=paths,
            raw_output_loc=raw_output_loc,
            loc_trajs=loc_trajs,
            usage_summary=usage_summary,
            replay_eval=replay_eval,
            runtime_history=runtime_history,
            chief_input=chief_input,
            errors=errors,
            selected_step=selected_step,
            selected_message=selected_message,
        )
        _write_json(paths["replay_result"], result)
        return result
    finally:
        reset_current_issue()
