from __future__ import annotations

import contextlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .utils import tokenize_args

# ---------------------------------------------------------------------------
# Central place for model endpoint configuration.
#
# You can edit these constants directly, or set the corresponding environment
# variables before running the CLI. Environment variables take precedence.
# ---------------------------------------------------------------------------

# Your API key (or set OPENAI_API_KEY in the environment).
OPENAI_API_KEY = ""

# Your custom OpenAI-compatible base URL (or set OPENAI_BASE_URL).
OPENAI_BASE_URL = ""

# A default model name to inject if sweagent args do not already specify one.
DEFAULT_MODEL = "gpt-5.1"

# Optional dataset override for datasets.load_dataset(...).
SWE_BENCH_DATASET = ""

# Hugging Face mirror settings (useful in restricted networks).
HUGGINGFACE_HUB_URL = "https://mirrors.tuna.tsinghua.edu.cn/hugging-face-hub"
HF_DATASETS_URL = "https://mirrors.tuna.tsinghua.edu.cn/hugging-face-datasets"
HF_METRICS_URL = "https://mirrors.tuna.tsinghua.edu.cn/hugging-face-metrics"

# Default container image used when we need to populate `image_name` for
# SWE-agent's simple file instances.
DEFAULT_IMAGE_NAME = "python:3.11"

# ---------------------------------------------------------------------------
# SWE-agent 1.1.0+ batch-instance defaults (for SWE-bench).
# ---------------------------------------------------------------------------

# Preferred subcommand when we need to auto-construct instance args.
DEFAULT_SUBCOMMAND = "run-batch"

# Instance source type. Typical values: "swe_bench" or "file".
INSTANCES_TYPE = "file"

# SWE-bench-specific defaults.
SWEBENCH_SUBSET = "verified"
SWEBENCH_SPLIT = "test"

# If you run offline, set INSTANCES_TYPE="file" and point this to a local
# json/jsonl/yaml instances file (or a SWE-bench parquet export) that contains
# SWE-bench rows.
#
# This repo includes both dev/test parquet exports under `dataset/`; we default
# to the verified **test** split so new runs don't accidentally pull from dev.
INSTANCES_PATH = "dataset/test-00000-of-00001.parquet"

# Any extra environment variables you want to set for the run.
EXTRA_ENV: dict[str, str] = {}


MODEL_FLAG_CANDIDATES = [
    "--agent.model.name",
    "--model",
    "--model_name",
    "--model-name",
]

API_BASE_FLAG_CANDIDATES = [
    "--agent.model.api_base",
    "--agent.model.api-base",
    "--api_base",
    "--api-base",
]


def normalize_instances_path(path_value: str) -> str:
    raw = str(path_value or "").strip()
    if not raw:
        return raw
    if raw.startswith("/"):
        return str(Path(raw).resolve())
    if os.name != "nt":
        match = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
        if match:
            drive = match.group(1).lower()
            suffix = match.group(2).replace("\\", "/")
            return str(Path(f"/mnt/{drive}/{suffix}").resolve())
    return str(Path(raw).resolve())


@dataclass
class EnvSettings:
    api_key: str = ""
    base_url: str = ""
    default_model: str = ""
    dataset_name: str = ""
    huggingface_hub_url: str = ""
    hf_datasets_url: str = ""
    hf_metrics_url: str = ""
    default_image_name: str = ""
    default_subcommand: str = ""
    instances_type: str = ""
    swebench_subset: str = ""
    swebench_split: str = ""
    instances_path: str = ""
    extra_env: dict[str, str] | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "api_key_present": bool(self.api_key),
            "base_url": self.base_url or None,
            "default_model": self.default_model or None,
            "dataset_name": self.dataset_name or None,
            "huggingface_hub_url": self.huggingface_hub_url or None,
            "hf_datasets_url": self.hf_datasets_url or None,
            "hf_metrics_url": self.hf_metrics_url or None,
            "default_image_name": self.default_image_name or None,
            "default_subcommand": self.default_subcommand or None,
            "instances_type": self.instances_type or None,
            "swebench_subset": self.swebench_subset or None,
            "swebench_split": self.swebench_split or None,
            "instances_path_present": bool(self.instances_path),
            "extra_env_keys": sorted((self.extra_env or {}).keys()),
        }


def load_env_settings() -> EnvSettings:
    """
    Load settings from environment variables with env.py constants as fallback.
    """
    api_key = (
        os.environ.get("SWE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or OPENAI_API_KEY
    ).strip()
    base_url = (
        os.environ.get("SWE_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or OPENAI_BASE_URL
    ).strip()
    default_model = (
        os.environ.get("SWEAGENT_REPLAY_DEFAULT_MODEL")
        or os.environ.get("SWE_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or DEFAULT_MODEL
    ).strip()
    dataset_name = os.environ.get("SWE_BENCH_DATASET", SWE_BENCH_DATASET).strip()
    huggingface_hub_url = os.environ.get("HUGGINGFACE_HUB_URL", HUGGINGFACE_HUB_URL).strip()
    hf_datasets_url = os.environ.get("HF_DATASETS_URL", HF_DATASETS_URL).strip()
    hf_metrics_url = os.environ.get("HF_METRICS_URL", HF_METRICS_URL).strip()
    default_image_name = os.environ.get(
        "SWEAGENT_DEFAULT_IMAGE_NAME", DEFAULT_IMAGE_NAME
    ).strip()
    default_subcommand = os.environ.get(
        "SWEAGENT_REPLAY_DEFAULT_SUBCOMMAND", DEFAULT_SUBCOMMAND
    ).strip()
    instances_type = os.environ.get("SWEAGENT_INSTANCES_TYPE", INSTANCES_TYPE).strip()
    swebench_subset = os.environ.get(
        "SWEAGENT_SWEBENCH_SUBSET", SWEBENCH_SUBSET
    ).strip()
    swebench_split = os.environ.get(
        "SWEAGENT_SWEBENCH_SPLIT", SWEBENCH_SPLIT
    ).strip()
    instances_path = os.environ.get(
        "SWEAGENT_INSTANCES_PATH",
        os.environ.get("SWE_INSTANCES_PATH", INSTANCES_PATH),
    ).strip()
    instances_path = normalize_instances_path(instances_path)
    return EnvSettings(
        api_key=api_key,
        base_url=base_url,
        default_model=default_model,
        dataset_name=dataset_name,
        huggingface_hub_url=huggingface_hub_url,
        hf_datasets_url=hf_datasets_url,
        hf_metrics_url=hf_metrics_url,
        default_image_name=default_image_name,
        default_subcommand=default_subcommand,
        instances_type=instances_type,
        swebench_subset=swebench_subset,
        swebench_split=swebench_split,
        instances_path=instances_path,
        extra_env=dict(EXTRA_ENV),
    )


def _has_model_flag(tokens: list[str]) -> bool:
    lowered = [t.lower() for t in tokens]
    if any(flag.lower() in lowered for flag in MODEL_FLAG_CANDIDATES):
        return True
    # Heuristic fallback: any long flag that mentions "model".
    return any(t.startswith("--") and "model" in t.lower() for t in tokens)


def enrich_sweagent_args_with_env(
    sweagent_args: str | list[str] | None, default_model: str, api_base: str | None = None
) -> list[str]:
    """
    Ensure a default model is present if the args do not already specify one.
    """
    if isinstance(sweagent_args, list):
        tokens = list(sweagent_args)
    else:
        tokens = tokenize_args(sweagent_args)
    if default_model and not _has_model_flag(tokens):
        tokens.extend(["--agent.model.name", default_model])
    if api_base:
        lowered = [t.lower() for t in tokens]
        if not any(flag.lower() in lowered for flag in API_BASE_FLAG_CANDIDATES):
            tokens.extend(["--agent.model.api_base", api_base])
    return tokens


def default_batch_instance_args(
    *,
    instance_id: str,
    instances_type: str,
    swebench_subset: str,
    swebench_split: str,
    instances_path: str,
) -> list[str]:
    """
    Construct a minimal `--instances.*` configuration for run-batch.
    """
    inst_type = (instances_type or "swe_bench").strip()
    args: list[str] = ["--instances.type", inst_type]
    if inst_type == "file" and instances_path:
        args.extend(["--instances.path", normalize_instances_path(instances_path)])
    elif inst_type == "swe_bench":
        if swebench_subset:
            args.extend(["--instances.subset", swebench_subset])
        if swebench_split:
            args.extend(["--instances.split", swebench_split])
    local_image_only = (
        str(os.environ.get("SWEAGENT_LOCAL_IMAGE_ONLY") or "").strip().lower() in {"1", "true", "yes", "on"}
        or str(os.environ.get("SWEAGENT_PREPARE_LOCAL_IMAGES") or "").strip().lower() in {"1", "true", "yes", "on"}
        or str(os.environ.get("SWEBENCH_EVAL_MODE") or "").strip().lower() == "local"
        or str(swebench_split or "").strip().lower() == "dev"
    )
    if local_image_only:
        args.extend(["--instances.deployment.pull", "never"])
    # Filter to the provided instance id and limit to a single instance.
    args.extend(["--instances.filter", instance_id, "--instances.slice", ":1"])
    return args


def _build_env_patch(settings: EnvSettings) -> dict[str, str]:
    """
    Build a conservative set of OpenAI-compatible environment variables.
    """
    patch: dict[str, str] = {}
    if settings.api_key:
        # Many libraries honor one or more of these keys.
        patch["OPENAI_API_KEY"] = settings.api_key
        patch["OPENAI_API_TOKEN"] = settings.api_key
        patch["LITELLM_API_KEY"] = settings.api_key
    if settings.base_url:
        # Different clients check different names.
        patch["OPENAI_BASE_URL"] = settings.base_url
        patch["OPENAI_API_BASE"] = settings.base_url
        patch["LITELLM_API_BASE"] = settings.base_url
    if settings.dataset_name:
        patch["SWE_BENCH_DATASET"] = settings.dataset_name
    if settings.huggingface_hub_url:
        patch["HUGGINGFACE_HUB_URL"] = settings.huggingface_hub_url
        # Hugging Face libraries typically honor HF_ENDPOINT / HF_HUB_ENDPOINT.
        patch["HF_ENDPOINT"] = settings.huggingface_hub_url
        patch["HF_HUB_ENDPOINT"] = settings.huggingface_hub_url
    if settings.hf_datasets_url:
        patch["HF_DATASETS_URL"] = settings.hf_datasets_url
    if settings.hf_metrics_url:
        patch["HF_METRICS_URL"] = settings.hf_metrics_url
    for key, value in (settings.extra_env or {}).items():
        if value is not None:
            patch[str(key)] = str(value)
    return patch


@contextlib.contextmanager
def apply_env_context(settings: EnvSettings) -> Iterator[dict[str, str]]:
    """
    Temporarily apply environment variables for a run and then restore them.
    """
    patch = _build_env_patch(settings)
    if not patch:
        yield patch
        return
    previous: dict[str, str | None] = {key: os.environ.get(key) for key in patch}
    try:
        os.environ.update(patch)
        yield patch
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
