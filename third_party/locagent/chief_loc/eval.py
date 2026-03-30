from __future__ import annotations

from typing import Any

from .dataset import derive_ground_truth

DEFAULT_SUCCESS_GATE_METRIC = "entity_hit_at_1"
METRIC_KEYS = (
    "file_hit_at_1",
    "file_hit_at_k",
    "module_hit_at_1",
    "module_hit_at_k",
    "entity_hit_at_1",
    "entity_hit_at_k",
)


def _normalize_ranked_list(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []

    # Support both merged flat lists and multi-sample nested lists.
    if values and all(isinstance(item, list) for item in values):
        flattened: list[str] = []
        for sub in values:
            if not isinstance(sub, list):
                continue
            for item in sub:
                text = str(item or "").strip()
                if text and text not in flattened:
                    flattened.append(text)
        return flattened

    normalized: list[str] = []
    for item in values:
        text = str(item or "").strip()
        if text and text not in normalized:
            normalized.append(text)
    return normalized


def _hit_at_k(predictions: list[str], ground_truth: list[str], k: int) -> bool:
    if not ground_truth:
        return False
    limit = max(0, int(k))
    return any(pred in set(ground_truth) for pred in predictions[:limit])


def _hit_at_1(predictions: list[str], ground_truth: list[str]) -> bool:
    if not ground_truth or not predictions:
        return False
    return predictions[0] in set(ground_truth)


def evaluate_predictions(
    *,
    found_files: Any,
    found_modules: Any,
    found_entities: Any,
    ground_truth: dict[str, list[str]],
    k: int = 5,
    success_gate_metric: str = DEFAULT_SUCCESS_GATE_METRIC,
) -> dict[str, Any]:
    ranked_files = _normalize_ranked_list(found_files)
    ranked_modules = _normalize_ranked_list(found_modules)
    ranked_entities = _normalize_ranked_list(found_entities)

    metrics = {
        "file_hit_at_1": _hit_at_1(ranked_files, ground_truth.get("files", [])),
        "file_hit_at_k": _hit_at_k(ranked_files, ground_truth.get("files", []), k),
        "module_hit_at_1": _hit_at_1(ranked_modules, ground_truth.get("modules", [])),
        "module_hit_at_k": _hit_at_k(ranked_modules, ground_truth.get("modules", []), k),
        "entity_hit_at_1": _hit_at_1(ranked_entities, ground_truth.get("entities", [])),
        "entity_hit_at_k": _hit_at_k(ranked_entities, ground_truth.get("entities", []), k),
    }
    return {
        "success_gate_metric": success_gate_metric,
        "success_gate": bool(metrics.get(success_gate_metric, False)),
        "k": int(k),
        **metrics,
        "ground_truth_counts": {
            "files": len(ground_truth.get("files", [])),
            "modules": len(ground_truth.get("modules", [])),
            "entities": len(ground_truth.get("entities", [])),
        },
        "prediction_counts": {
            "files": len(ranked_files),
            "modules": len(ranked_modules),
            "entities": len(ranked_entities),
        },
        "prediction_preview": {
            "files": ranked_files[:k],
            "modules": ranked_modules[:k],
            "entities": ranked_entities[:k],
        },
    }


def evaluate_instance_output(
    *,
    instance: dict[str, Any],
    output_payload: dict[str, Any],
    k: int = 5,
    success_gate_metric: str = DEFAULT_SUCCESS_GATE_METRIC,
) -> dict[str, Any]:
    ground_truth = derive_ground_truth(instance)
    result = evaluate_predictions(
        found_files=output_payload.get("found_files"),
        found_modules=output_payload.get("found_modules"),
        found_entities=output_payload.get("found_entities"),
        ground_truth=ground_truth,
        k=k,
        success_gate_metric=success_gate_metric,
    )
    result["instance_id"] = instance.get("instance_id")
    result["ground_truth"] = ground_truth
    return result


def retarget_eval_result(
    eval_result: dict[str, Any],
    *,
    success_gate_metric: str = DEFAULT_SUCCESS_GATE_METRIC,
) -> dict[str, Any]:
    result = dict(eval_result or {})
    result["success_gate_metric"] = success_gate_metric
    result["success_gate"] = bool(result.get(success_gate_metric, False))
    return result


def extract_metric_view(eval_result: dict[str, Any]) -> dict[str, Any]:
    result = dict(eval_result or {})
    return {
        "success_gate_metric": result.get("success_gate_metric"),
        "success_gate": bool(result.get("success_gate")),
        **{key: result.get(key) for key in METRIC_KEYS},
        "prediction_preview": result.get("prediction_preview"),
        "ground_truth_counts": result.get("ground_truth_counts"),
        "prediction_counts": result.get("prediction_counts"),
    }
