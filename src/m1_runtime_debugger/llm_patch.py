from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .llm_cache import LLMRecorder, stable_hash, to_jsonable, utcnow_iso
from .m1_guardrails import adapt_magentic_one_response
from .runtime_bridge import snapshot_runtime_state

MESSAGE_PARAM_NAMES = [
    "messages",
    "msgs",
    "chat_messages",
    "prompt_messages",
    "history",
    "prompt",
]
TEMP_PARAM_NAMES = ["temperature", "temp"]


@contextlib.contextmanager
def recursion_guard() -> Any:
    depth = _DEPTH.get()
    token = _DEPTH.set(depth + 1)
    try:
        yield depth
    finally:
        _DEPTH.reset(token)


_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar("ase327_llm_patch_depth", default=0)


def _extra_retry_attempts() -> int:
    raw = str(os.environ.get("M1_LLM_CONNECTION_RETRIES") or "2").strip()
    try:
        return max(0, int(raw))
    except Exception:
        return 2


def _retry_delay_seconds(attempt_idx: int) -> float:
    raw = str(os.environ.get("M1_LLM_RETRY_BASE_DELAY") or "1.5").strip()
    try:
        base = max(0.25, float(raw))
    except Exception:
        base = 1.5
    return min(12.0, base * (2 ** max(0, attempt_idx)))


def _should_retry_llm_exception(exc: Exception) -> bool:
    cls_name = type(exc).__name__
    module_name = type(exc).__module__
    message = str(exc or "").lower()
    retryable_names = {
        "APIConnectionError",
        "APITimeoutError",
        "RemoteProtocolError",
        "ReadTimeout",
        "WriteTimeout",
        "ConnectTimeout",
        "PoolTimeout",
        "TimeoutException",
        "ConnectError",
        "ReadError",
        "WriteError",
        "ProtocolError",
    }
    if cls_name in retryable_names:
        return True
    if module_name.startswith("httpx") or module_name.startswith("httpcore"):
        return True
    retryable_fragments = (
        "connection error",
        "server disconnected without sending a response",
        "remoteprotocolerror",
        "connection reset",
        "connection aborted",
        "temporarily unavailable",
        "timed out",
        "timeout",
        "broken pipe",
        "econnreset",
        "eof occurred in violation of protocol",
        "502 bad gateway",
        "503 service unavailable",
        "504 gateway timeout",
    )
    return any(fragment in message for fragment in retryable_fragments)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False))
        f.write("\n")


def _safe_signature(func: Callable[..., Any]) -> inspect.Signature | None:
    try:
        return inspect.signature(func)
    except Exception:
        return None


def _bind_args(sig: inspect.Signature | None, args: tuple[Any, ...], kwargs: dict[str, Any]):
    if sig is None:
        return None
    try:
        return sig.bind_partial(*args, **kwargs)
    except Exception:
        return None


def _find_messages(sig, bound, args, kwargs) -> tuple[list[Any] | None, str]:
    if bound and sig:
        for name in MESSAGE_PARAM_NAMES:
            if name in bound.arguments:
                value = bound.arguments[name]
                if isinstance(value, list):
                    return value, f"param:{name}"
        for name, value in bound.arguments.items():
            if isinstance(value, dict) and isinstance(value.get("messages"), list):
                return value["messages"], f"dict:{name}.messages"
            if hasattr(value, "messages") and isinstance(getattr(value, "messages"), list):
                return getattr(value, "messages"), f"attr:{name}.messages"

    if isinstance(kwargs.get("messages"), list):
        return kwargs["messages"], "kwargs:messages"

    for idx, value in enumerate(args):
        if isinstance(value, dict) and isinstance(value.get("messages"), list):
            return value["messages"], f"args[{idx}].messages"

    return None, "not_found"


def _override_temperature(sig, bound, kwargs) -> None:
    if bound and sig:
        for name in TEMP_PARAM_NAMES:
            if name in bound.arguments and bound.arguments[name] != 0:
                bound.arguments[name] = 0
                return
        params = sig.parameters
        has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_var_kwargs:
            kwargs["temperature"] = 0
            return
    if "temperature" in kwargs:
        kwargs["temperature"] = 0


def _build_request_snapshot(func: Callable[..., Any], sig, bound, messages, message_location: str) -> dict[str, Any]:
    params = dict(bound.arguments) if bound else {}
    params.pop("self", None)
    for key in list(params):
        if key in MESSAGE_PARAM_NAMES:
            params.pop(key, None)
    snapshot = {
        "function": f"{func.__module__}.{getattr(func, '__qualname__', func.__name__)}",
        "message_location": message_location,
        "messages": to_jsonable(messages) if messages is not None else None,
        "params": to_jsonable(params),
    }
    if sig:
        snapshot["signature"] = str(sig)
    return snapshot


@dataclass
class ASELLMPatchContext:
    recorder: LLMRecorder
    mapping_path: Path | None = None
    debug_log_path: Path | None = None
    step_idx: int = 0
    patch_notes: list[dict[str, Any]] = field(default_factory=list)

    def next_step(self) -> int:
        self.step_idx += 1
        return self.step_idx

    def runtime_state(self) -> dict[str, int | None]:
        return snapshot_runtime_state()


def _record_mapping(ctx: ASELLMPatchContext, step_idx: int, runtime_state: dict[str, int | None], target_name: str) -> None:
    if ctx.mapping_path is None:
        return
    payload = {
        "step_idx": step_idx,
        "runtime_ts_next": runtime_state.get("runtime_ts_next"),
        "runtime_ts_prev": runtime_state.get("runtime_ts_prev"),
        "history_len": runtime_state.get("history_len"),
        "target": target_name,
        "time": utcnow_iso(),
    }
    try:
        _append_jsonl(ctx.mapping_path, payload)
    except Exception:
        pass


def _debug_log(ctx: ASELLMPatchContext, msg: str) -> None:
    if ctx.debug_log_path is None:
        return
    try:
        ctx.debug_log_path.parent.mkdir(parents=True, exist_ok=True)
        with ctx.debug_log_path.open("a", encoding="utf-8") as f:
            f.write(f"{utcnow_iso()} {msg}\n")
    except Exception:
        return


@dataclass
class PatchTarget:
    container: Any
    attr_name: str
    func: Callable[..., Any]
    qualname: str


@dataclass
class PatchSession:
    patched: list[tuple[PatchTarget, Callable[..., Any]]] = field(default_factory=list)

    def restore(self) -> None:
        for target, original in reversed(self.patched):
            setattr(target.container, target.attr_name, original)


_PATCHED_IDS: set[tuple[int, str]] = set()


def _wrap_callable(target: PatchTarget, ctx: ASELLMPatchContext) -> Callable[..., Any]:
    original = target.func
    is_async = inspect.iscoroutinefunction(original)

    async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
        with recursion_guard() as depth:
            if depth > 0:
                return await original(*args, **kwargs)
            step_idx = ctx.next_step()
            return await _handle_call(step_idx, ctx, target, original, args, kwargs, True)

    def _sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        with recursion_guard() as depth:
            if depth > 0:
                return original(*args, **kwargs)
            step_idx = ctx.next_step()
            return _handle_call(step_idx, ctx, target, original, args, kwargs, False)

    wrapper = _async_wrapper if is_async else _sync_wrapper
    wrapper.__name__ = getattr(original, "__name__", target.attr_name)
    wrapper.__qualname__ = getattr(original, "__qualname__", target.qualname)
    wrapper.__doc__ = getattr(original, "__doc__", None)
    wrapper.__wrapped__ = original  # type: ignore[attr-defined]
    setattr(wrapper, "__ase327_llm_patched__", True)
    return wrapper


def _handle_call(
    step_idx: int,
    ctx: ASELLMPatchContext,
    target: PatchTarget,
    original: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    is_async: bool,
) -> Any:
    sig = _safe_signature(original)
    bound = _bind_args(sig, args, kwargs)
    messages, message_location = _find_messages(sig, bound, args, kwargs)
    _override_temperature(sig, bound, kwargs)
    request_snapshot = _build_request_snapshot(original, sig, bound, messages, message_location)
    runtime_state = ctx.runtime_state()
    _record_mapping(ctx, step_idx, runtime_state, target.qualname)

    call_args = bound.args if bound else args
    call_kwargs = bound.kwargs if bound else kwargs
    meta = {
        "mode": "record",
        "target": target.qualname,
        "request_hash": stable_hash(request_snapshot),
        "runtime_ts_prev": runtime_state.get("runtime_ts_prev"),
        "runtime_ts_next": runtime_state.get("runtime_ts_next"),
        "history_len": runtime_state.get("history_len"),
        "request_message_count": len(messages) if messages is not None else 0,
    }

    if is_async:
        async def _call_async() -> Any:
            start = time.time()
            response: Any | None = None
            retry_count = 0
            try:
                extra_retries = _extra_retry_attempts()
                for attempt_idx in range(extra_retries + 1):
                    try:
                        response = await original(*call_args, **call_kwargs)
                        retry_count = attempt_idx
                        break
                    except Exception as exc:
                        if attempt_idx >= extra_retries or not _should_retry_llm_exception(exc):
                            _debug_log(
                                ctx,
                                f"[step {step_idx}] failure target={target.qualname} "
                                f"attempt={attempt_idx + 1}/{extra_retries + 1} exc={type(exc).__name__}: {exc}",
                            )
                            raise
                        delay_s = _retry_delay_seconds(attempt_idx)
                        _debug_log(
                            ctx,
                            f"[step {step_idx}] retry target={target.qualname} "
                            f"attempt={attempt_idx + 1}/{extra_retries + 1} delay={delay_s:.2f}s "
                            f"exc={type(exc).__name__}: {exc}",
                        )
                        await asyncio.sleep(delay_s)
            finally:
                _debug_log(ctx, f"[step {step_idx}] exit target={target.qualname} duration={time.time() - start:.2f}s")
            adapted, adapt_reason = adapt_magentic_one_response(request_snapshot=request_snapshot, response=response)
            if adapted:
                meta["guardrail_applied"] = adapt_reason
                _debug_log(ctx, f"[step {step_idx}] guardrail applied reason={adapt_reason}")
            meta["llm_retry_count"] = retry_count
            ctx.recorder.record(step_idx, request_snapshot, response, meta)
            return response
        return _call_async()

    start = time.time()
    response: Any | None = None
    retry_count = 0
    try:
        extra_retries = _extra_retry_attempts()
        for attempt_idx in range(extra_retries + 1):
            try:
                response = original(*call_args, **call_kwargs)
                retry_count = attempt_idx
                break
            except Exception as exc:
                if attempt_idx >= extra_retries or not _should_retry_llm_exception(exc):
                    _debug_log(
                        ctx,
                        f"[step {step_idx}] failure target={target.qualname} "
                        f"attempt={attempt_idx + 1}/{extra_retries + 1} exc={type(exc).__name__}: {exc}",
                    )
                    raise
                delay_s = _retry_delay_seconds(attempt_idx)
                _debug_log(
                    ctx,
                    f"[step {step_idx}] retry target={target.qualname} "
                    f"attempt={attempt_idx + 1}/{extra_retries + 1} delay={delay_s:.2f}s "
                    f"exc={type(exc).__name__}: {exc}",
                )
                time.sleep(delay_s)
    finally:
        _debug_log(ctx, f"[step {step_idx}] exit target={target.qualname} duration={time.time() - start:.2f}s")
    adapted, adapt_reason = adapt_magentic_one_response(request_snapshot=request_snapshot, response=response)
    if adapted:
        meta["guardrail_applied"] = adapt_reason
        _debug_log(ctx, f"[step {step_idx}] guardrail applied reason={adapt_reason}")
    meta["llm_retry_count"] = retry_count
    ctx.recorder.record(step_idx, request_snapshot, response, meta)
    return response


def _iter_callable_candidates(root: Any, label: str) -> list[PatchTarget]:
    candidates: list[PatchTarget] = []
    seen: set[tuple[int, str]] = set()

    def _maybe_add(container: Any, attr_name: str, qualname: str) -> None:
        key = (id(container), attr_name)
        if key in seen:
            return
        seen.add(key)
        try:
            func = getattr(container, attr_name)
        except Exception:
            return
        if not callable(func):
            return
        if getattr(func, "__ase327_llm_patched__", False):
            return
        sig = _safe_signature(func)
        if sig is None:
            return
        has_message_like = any(p in sig.parameters for p in MESSAGE_PARAM_NAMES)
        has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not has_message_like and not has_var_kwargs:
            return
        candidates.append(PatchTarget(container=container, attr_name=attr_name, func=func, qualname=qualname))

    for attr_name in dir(root):
        if attr_name.startswith("__"):
            continue
        try:
            value = getattr(root, attr_name)
        except Exception:
            continue
        if callable(value) and any(k in attr_name.lower() for k in ("create", "complete", "chat", "call")):
            _maybe_add(root, attr_name, f"{label}.{attr_name}")
        if attr_name in {"chat", "completions", "responses", "client", "_client", "_raw_client"} and value is not None:
            for nested_attr in dir(value):
                if nested_attr.startswith("__"):
                    continue
                if any(k in nested_attr.lower() for k in ("create", "complete", "chat", "call")):
                    _maybe_add(value, nested_attr, f"{label}.{attr_name}.{nested_attr}")
            try:
                nested_comp = getattr(value, "completions")
            except Exception:
                nested_comp = None
            if nested_comp is not None:
                _maybe_add(nested_comp, "create", f"{label}.{attr_name}.completions.create")
    return candidates


def _fallback_openai_targets() -> list[PatchTarget]:
    targets: list[PatchTarget] = []
    try:
        chat_mod = __import__("openai.resources.chat.completions", fromlist=["Completions", "AsyncCompletions"])
        for cls_name in ("Completions", "AsyncCompletions"):
            cls = getattr(chat_mod, cls_name, None)
            if cls is None:
                continue
            func = getattr(cls, "create", None)
            if func is None or getattr(func, "__ase327_llm_patched__", False):
                continue
            targets.append(PatchTarget(container=cls, attr_name="create", func=func, qualname=f"openai.{cls_name}.create"))
    except Exception:
        pass
    return targets


def install_llm_patch(client: Any, ctx: ASELLMPatchContext) -> PatchSession:
    session = PatchSession()
    targets = _iter_callable_candidates(client, client.__class__.__name__)
    if hasattr(client, "_client"):
        try:
            targets.extend(_iter_callable_candidates(getattr(client, "_client"), f"{client.__class__.__name__}._client"))
        except Exception:
            pass
    targets.extend(_fallback_openai_targets())

    unique_targets: list[PatchTarget] = []
    seen: set[tuple[int, str]] = set()
    for target in targets:
        key = (id(target.container), target.attr_name)
        if key in seen or key in _PATCHED_IDS:
            continue
        seen.add(key)
        unique_targets.append(target)

    if not unique_targets:
        raise RuntimeError("No LLM call targets found to patch in SynDebug M1 runtime.")

    for target in unique_targets:
        original = getattr(target.container, target.attr_name)
        if getattr(original, "__ase327_llm_patched__", False):
            continue
        wrapper = _wrap_callable(target, ctx)
        setattr(target.container, target.attr_name, wrapper)
        session.patched.append((target, original))
        _PATCHED_IDS.add((id(target.container), target.attr_name))
        ctx.patch_notes.append({"target": target.qualname})
        _debug_log(ctx, f"patched target={target.qualname}")

    if not session.patched:
        raise RuntimeError("SynDebug M1 LLM patch install found only already-patched targets.")
    return session
