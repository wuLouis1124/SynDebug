import asyncio
import atexit
import os
from pathlib import Path
import sys
from typing import Any

from autogen_agentchat.ui import Console
from autogen_ext.teams.magentic_one import MagenticOne
from autogen_ext.models.openai import OpenAIChatCompletionClient

PROJECT_ROOT = Path(__file__).parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from m1_runtime_debugger.env import configure_warning_filters, env_get, load_project_dotenv
from m1_runtime_debugger.llm_cache import LLMRecorder
from m1_runtime_debugger.llm_patch import ASELLMPatchContext, install_llm_patch

load_project_dotenv()
configure_warning_filters()

_PATCH_SESSION = None
_PATCH_CTX = None
_CODE_EXECUTOR = None
_CODE_EXECUTOR_CLEANUP_REGISTERED = False


def _default_llm_dir() -> Path:
    scenario_id = os.environ.get("M1_SCENARIO_ID", "adhoc")
    base = PROJECT_ROOT / "logs" / f"scenario_{scenario_id}" / "record" / "llm"
    return Path(os.environ.get("M1_LLM_RECORD_DIR", str(base)))


def _default_code_work_dir() -> Path:
    explicit = os.environ.get("M1_CODE_WORK_DIR")
    if explicit:
        work_dir = Path(explicit)
    else:
        session_out_dir = os.environ.get("M1_SESSION_OUT_DIR")
        if session_out_dir:
            work_dir = Path(session_out_dir) / "workspace"
        else:
            scenario_id = os.environ.get("M1_SCENARIO_ID", "adhoc")
            work_dir = PROJECT_ROOT / "logs" / f"scenario_{scenario_id}" / "workspace"
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir


def _stop_code_executor_sync() -> None:
    global _CODE_EXECUTOR
    executor = _CODE_EXECUTOR
    if executor is None:
        return
    try:
        asyncio.run(executor.stop())
    except Exception:
        pass
    _CODE_EXECUTOR = None


def _ensure_code_executor_cleanup() -> None:
    global _CODE_EXECUTOR_CLEANUP_REGISTERED
    if _CODE_EXECUTOR_CLEANUP_REGISTERED:
        return
    atexit.register(_stop_code_executor_sync)
    _CODE_EXECUTOR_CLEANUP_REGISTERED = True


async def _build_code_executor():
    global _CODE_EXECUTOR
    if _CODE_EXECUTOR is not None:
        return _CODE_EXECUTOR

    work_dir = _default_code_work_dir()
    preferred = os.environ.get("M1_CODE_EXECUTOR", "local").strip().lower()
    last_error: Exception | None = None

    if preferred in {"docker", "auto"}:
        try:
            from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor

            executor = DockerCommandLineCodeExecutor(work_dir=str(work_dir))
            await executor.start()
            _CODE_EXECUTOR = executor
            _ensure_code_executor_cleanup()
            print(f"[SynDebug/M1] Started Docker code executor -> {work_dir}")
            return executor
        except Exception as exc:
            last_error = exc
            print(f"[SynDebug/M1] Docker code executor unavailable, falling back to local executor: {exc}")

    from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor

    executor = LocalCommandLineCodeExecutor(work_dir=str(work_dir))
    await executor.start()
    _CODE_EXECUTOR = executor
    _ensure_code_executor_cleanup()
    if preferred == "docker" and last_error is not None:
        print(f"[SynDebug/M1] Using Local code executor fallback -> {work_dir}")
    else:
        print(f"[SynDebug/M1] Started Local code executor -> {work_dir}")
    return executor


def _candidate_model_info_payloads() -> list[dict[str, Any]]:
    base = {
        "vision": False,
        "function_calling": True,
        "json_output": True,
        "structured_output": True,
    }
    family_candidates: list[Any] = []
    try:
        from autogen_core.models import ModelFamily  # type: ignore
        for attr in ("UNKNOWN", "GPT_4O", "GPT_4", "O1", "R1"):
            if hasattr(ModelFamily, attr):
                family_candidates.append(getattr(ModelFamily, attr))
        try:
            family_candidates.extend(list(ModelFamily))  # type: ignore[arg-type]
        except Exception:
            pass
    except Exception:
        pass
    family_candidates.extend(["unknown", "gpt-4o", "openai"])

    dedup: list[Any] = []
    seen = set()
    for fam in family_candidates:
        key = repr(fam)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(fam)

    payloads: list[dict[str, Any]] = []
    for fam in dedup:
        item = dict(base)
        item["family"] = fam
        payloads.append(item)
    return payloads or [{**base, "family": "unknown"}]


def _build_chat_client() -> OpenAIChatCompletionClient:
    model = os.environ.get("M1_MODEL") or env_get("OPENAI_MODEL", "gpt-4o")
    api_key = env_get("M1_API_KEY", env_get("OPENAI_API_KEY", ""))
    base_url = env_get("M1_BASE_URL", env_get("OPENAI_BASE_URL", ""))
    timeout_s = env_get("M1_TIMEOUT", env_get("OPENAI_TIMEOUT", 120, int), int)
    max_retries = env_get("M1_MAX_RETRIES", env_get("OPENAI_MAX_RETRIES", 3, int), int)

    print(f"[SynDebug/M1] Using model: {model}")
    if base_url:
        print(f"[SynDebug/M1] Using M1 base_url={base_url}")

    client_kwargs: dict[str, Any] = {
        "model": model,
        "timeout": timeout_s,
        "max_retries": max_retries,
        "temperature": 0,
        "top_p": 1,
    }
    if api_key:
        client_kwargs["api_key"] = api_key
    if base_url:
        client_kwargs["base_url"] = base_url

    try:
        return OpenAIChatCompletionClient(**client_kwargs)
    except ValueError as exc:
        if "model_info is required" not in str(exc).lower():
            raise
        last_exc: Exception = exc
        for model_info in _candidate_model_info_payloads():
            try:
                client = OpenAIChatCompletionClient(**client_kwargs, model_info=model_info)
                print(
                    f"[SynDebug/M1] Using fallback model_info for non-standard model '{model}'. family={model_info.get('family')!r}"
                )
                return client
            except Exception as inner:
                last_exc = inner
        raise last_exc


def _ensure_llm_recording(client: OpenAIChatCompletionClient) -> None:
    global _PATCH_SESSION, _PATCH_CTX
    if os.environ.get("M1_ENABLE_LLM_RECORD", "true").lower() not in {"1", "true", "yes", "on"}:
        return
    if _PATCH_SESSION is not None:
        return

    llm_dir = _default_llm_dir()
    llm_dir.mkdir(parents=True, exist_ok=True)
    recorder = LLMRecorder(llm_dir / "llm_record.jsonl")
    _PATCH_CTX = ASELLMPatchContext(
        recorder=recorder,
        mapping_path=llm_dir / "llm_step_map.jsonl",
        debug_log_path=llm_dir / "llm_debug.log",
    )
    _PATCH_SESSION = install_llm_patch(client, _PATCH_CTX)
    print(f"[SynDebug/M1] LLM logging enabled -> {llm_dir}")
    print(f"[SynDebug/M1] Patched targets: {len(_PATCH_SESSION.patched)}")


async def get_full_m1_team() -> MagenticOne:
    client = _build_chat_client()
    _ensure_llm_recording(client)
    code_executor = await _build_code_executor()
    m1 = MagenticOne(client=client, code_executor=code_executor)
    return m1


async def main() -> None:
    team = await get_full_m1_team()
    await Console(team.run_stream(task="Where can I take martial arts classes within a five-minute walk from the New York Stock Exchange after work (7-9 pm)?"))


if __name__ == "__main__":
    asyncio.run(main())
