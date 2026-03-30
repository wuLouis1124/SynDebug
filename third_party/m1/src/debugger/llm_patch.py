from __future__ import annotations

import contextlib
import contextvars
import inspect
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .llm_cache import LLMRecorder, LLMReplaySource, stable_hash, to_jsonable, utcnow_iso


MESSAGE_PARAM_NAMES = [
    "messages",
    "msgs",
    "chat_messages",
    "prompt_messages",
    "history",
    "prompt",
]
TEMP_PARAM_NAMES = ["temperature", "temp"]


class AttrDict(dict):
    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        return _to_attrdict(value)

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _to_attrdict(obj: Any) -> Any:
    if isinstance(obj, AttrDict):
        return obj
    if isinstance(obj, dict):
        return AttrDict({k: _to_attrdict(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_attrdict(v) for v in obj]
    return obj


def as_attrdict(obj: Any) -> Any:
    return _to_attrdict(obj)


@contextlib.contextmanager
def recursion_guard() -> Any:
    depth = _DEPTH.get()
    token = _DEPTH.set(depth + 1)
    try:
        yield depth
    finally:
        _DEPTH.reset(token)


_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar("gaia_llm_patch_depth", default=0)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True))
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


def _find_messages(sig, bound, args, kwargs) -> tuple[list[Any] | None, Callable[[list[Any]], None] | None, str]:
    if bound and sig:
        for name in MESSAGE_PARAM_NAMES:
            if name in bound.arguments:
                value = bound.arguments[name]
                if isinstance(value, list):
                    def setter(new_messages: list[Any], *, _name=name) -> None:
                        bound.arguments[_name] = new_messages

                    return value, setter, f"param:{name}"
        for name, value in bound.arguments.items():
            if isinstance(value, dict) and isinstance(value.get("messages"), list):
                def setter(new_messages: list[Any], *, _value=value) -> None:
                    _value["messages"] = new_messages

                return value["messages"], setter, f"dict:{name}.messages"
            if hasattr(value, "messages") and isinstance(getattr(value, "messages"), list):
                def setter(new_messages: list[Any], *, _value=value) -> None:
                    setattr(_value, "messages", new_messages)

                return getattr(value, "messages"), setter, f"attr:{name}.messages"

    if isinstance(kwargs.get("messages"), list):
        def setter(new_messages: list[Any]) -> None:
            kwargs["messages"] = new_messages

        return kwargs["messages"], setter, "kwargs:messages"

    for idx, value in enumerate(args):
        if isinstance(value, dict) and isinstance(value.get("messages"), list):
            def setter(new_messages: list[Any], *, _value=value) -> None:
                _value["messages"] = new_messages

            return value["messages"], setter, f"args[{idx}].messages"

    return None, None, "not_found"


def _override_temperature(sig, bound, kwargs, *, step_idx: int, overrides: list[dict[str, Any]]) -> None:
    def _set_temp(container: dict[str, Any], key: str, where: str) -> None:
        original = container.get(key)
        if original != 0:
            container[key] = 0
            overrides.append({"step_idx": step_idx, "original": original, "overridden": 0, "where": where})

    if bound and sig:
        for name in TEMP_PARAM_NAMES:
            if name in bound.arguments:
                original = bound.arguments[name]
                if original != 0:
                    bound.arguments[name] = 0
                    overrides.append({"step_idx": step_idx, "original": original, "overridden": 0, "where": f"param:{name}"})
                return
        params = sig.parameters
        has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_var_kwargs:
            if "temperature" in kwargs:
                _set_temp(kwargs, "temperature", "kwargs:temperature")
            else:
                kwargs["temperature"] = 0
                overrides.append({"step_idx": step_idx, "original": None, "overridden": 0, "where": "kwargs:new"})
            return
        for name, value in bound.arguments.items():
            if isinstance(value, dict) and "temperature" in value:
                _set_temp(value, "temperature", f"dict:{name}.temperature")
                return

    if "temperature" in kwargs:
        _set_temp(kwargs, "temperature", "kwargs:temperature")


def _make_user_message(text: str) -> Any:
    try:
        from autogen_core.models import UserMessage
        try:
            return UserMessage(content=text, source="user")
        except Exception:
            return UserMessage(content=text)
    except Exception:
        return {"role": "user", "content": text}


def _message_summary(msg: Any) -> dict[str, Any]:
    payload = to_jsonable(msg)
    content = None
    source = None
    role = None
    if isinstance(payload, dict):
        content = payload.get("content")
        source = payload.get("source")
        role = payload.get("role")
    return {
        "hash": stable_hash(payload),
        "source": source,
        "role": role,
        "content_preview": str(content)[:240] if content is not None else None,
    }


def _replace_message_content(msg: Any, text: str) -> Any:
    if isinstance(msg, dict):
        out = dict(msg)
        out["content"] = text
        return out
    try:
        if hasattr(msg, "model_copy"):
            copied = msg.model_copy(deep=True)
            setattr(copied, "content", text)
            return copied
    except Exception:
        pass
    try:
        setattr(msg, "content", text)
        return msg
    except Exception:
        return _make_user_message(text)


def _apply_replace_input_only(
    messages: list[Any],
    replace_input_text: str | None,
) -> tuple[list[Any], dict[str, Any]]:
    new_msgs = list(messages)
    report: dict[str, Any] = {
        "mode": "replace_input_only",
        "applied": False,
        "replaced_indices": [],
        "notes": [],
    }
    if not new_msgs:
        fallback_text = str(replace_input_text or "").strip()
        if fallback_text:
            new_msgs.append(_make_user_message(fallback_text))
            report["applied"] = True
            report["replaced_indices"] = ["append_fallback"]
        else:
            report["notes"].append("empty_messages_and_empty_injection_text")
        return new_msgs, report

    replace_text = str(replace_input_text or "").strip()

    if replace_text:
        idx = len(new_msgs) - 1
        before = _message_summary(new_msgs[idx])
        new_msgs[idx] = _replace_message_content(new_msgs[idx], replace_text)
        after = _message_summary(new_msgs[idx])
        report["replaced_indices"].append(idx)
        report["replaced_input"] = {"index": idx, "before": before, "after": after}
        report["applied"] = True
    else:
        report["notes"].append("replace_input_text_empty")

    return new_msgs, report


@dataclass
class LLMPatchContext:
    mode: str
    recorder: LLMRecorder
    replay_source: LLMReplaySource | None = None
    inject_step: int | None = None
    inject_text: str | None = None
    inject_replace_input_text: str | None = None
    runtime_ts_provider: Callable[[], int | None] | None = None
    history_len_provider: Callable[[], int | None] | None = None
    mapping_path: Path | None = None
    mismatch_path: Path | None = None
    inject_report_path: Path | None = None
    debug_log_path: Path | None = None
    step_idx: int = 0
    temperature_overrides: list[dict[str, Any]] = field(default_factory=list)

    def next_step(self) -> int:
        self.step_idx += 1
        return self.step_idx

    def runtime_ts(self) -> int | None:
        if self.runtime_ts_provider is None:
            return None
        try:
            return self.runtime_ts_provider()
        except Exception:
            return None

    def history_len(self) -> int | None:
        if self.history_len_provider is None:
            return None
        try:
            return self.history_len_provider()
        except Exception:
            return None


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


def _debug_log(ctx: LLMPatchContext, msg: str) -> None:
    if ctx.debug_log_path is None:
        return
    try:
        ctx.debug_log_path.parent.mkdir(parents=True, exist_ok=True)
        with ctx.debug_log_path.open("a", encoding="utf-8") as f:
            f.write(f"{utcnow_iso()} {msg}\n")
    except Exception:
        return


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


def _record_mapping(ctx: LLMPatchContext, step_idx: int) -> None:
    if ctx.mapping_path is None:
        return
    ts_next = ctx.runtime_ts()
    ts_prev = None
    if ts_next is not None and ts_next > 0:
        ts_prev = ts_next - 1
    payload = {
        "step_idx": step_idx,
        "runtime_ts_next": ts_next,
        "runtime_ts_prev": ts_prev,
        "history_len": ctx.history_len(),
        "time": utcnow_iso(),
    }
    try:
        _append_jsonl(ctx.mapping_path, payload)
    except Exception:
        pass


def _replay_response(payload: dict[str, Any]) -> Any:
    return as_attrdict(payload.get("response"))


def _wrap_callable(target: PatchTarget, ctx: LLMPatchContext) -> Callable[..., Any]:
    original = target.func
    is_async = inspect.iscoroutinefunction(original)

    async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
        with recursion_guard() as depth:
            if depth > 0:
                return await original(*args, **kwargs)
            step_idx = ctx.next_step()
            _debug_log(ctx, f"[step {step_idx}] wrapper_enter target={target.qualname} async=True")
            return await _handle_call(step_idx, ctx, target, original, args, kwargs, True)

    def _sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        with recursion_guard() as depth:
            if depth > 0:
                return original(*args, **kwargs)
            step_idx = ctx.next_step()
            _debug_log(ctx, f"[step {step_idx}] wrapper_enter target={target.qualname} async=False")
            return _handle_call(step_idx, ctx, target, original, args, kwargs, False)

    wrapper = _async_wrapper if is_async else _sync_wrapper
    wrapper.__name__ = getattr(original, "__name__", target.attr_name)
    wrapper.__qualname__ = getattr(original, "__qualname__", target.qualname)
    wrapper.__doc__ = getattr(original, "__doc__", None)
    wrapper.__wrapped__ = original  # type: ignore[attr-defined]
    return wrapper


def _handle_call(
    step_idx: int,
    ctx: LLMPatchContext,
    target: PatchTarget,
    original: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    is_async: bool,
) -> Any:
    sig = _safe_signature(original)
    bound = _bind_args(sig, args, kwargs)
    messages, set_messages, message_location = _find_messages(sig, bound, args, kwargs)

    _override_temperature(sig, bound, kwargs, step_idx=step_idx, overrides=ctx.temperature_overrides)

    if (
        ctx.mode == "replay"
        and ctx.inject_step is not None
        and step_idx == int(ctx.inject_step)
        and messages is not None
        and set_messages is not None
    ):
        injected, inject_report = _apply_replace_input_only(
            messages=messages,
            replace_input_text=ctx.inject_replace_input_text or ctx.inject_text,
        )
        set_messages(injected)
        messages = injected
        if ctx.inject_report_path is not None:
            _append_jsonl(
                ctx.inject_report_path,
                {
                    "step_idx": step_idx,
                    "time": utcnow_iso(),
                    **inject_report,
                },
            )

    request_snapshot = _build_request_snapshot(original, sig, bound, messages, message_location)
    request_hash = stable_hash(request_snapshot)
    _record_mapping(ctx, step_idx)

    if ctx.mode == "replay" and ctx.replay_source and ctx.inject_step is not None:
        if step_idx < int(ctx.inject_step):
            mismatch = ctx.replay_source.validate_request(step_idx, request_snapshot)
            if mismatch and ctx.mismatch_path is not None:
                _append_jsonl(
                    ctx.mismatch_path,
                    {
                        "step_idx": step_idx,
                        "expected_request_hash": mismatch.expected_request_hash,
                        "actual_request_hash": mismatch.actual_request_hash,
                        "note": mismatch.note,
                    },
                )

    call_args = bound.args if bound else args
    call_kwargs = bound.kwargs if bound else kwargs

    meta = {
        "mode": ctx.mode,
        "target": target.qualname,
        "request_hash": request_hash,
        "runtime_ts_next": ctx.runtime_ts(),
        "runtime_ts_prev": (ctx.runtime_ts() - 1) if ctx.runtime_ts() and ctx.runtime_ts() > 0 else None,
    }

    if is_async:
        async def _call_async() -> Any:
            start = time.time()
            try:
                response = await original(*call_args, **call_kwargs)
            finally:
                _debug_log(ctx, f"[step {step_idx}] exit target={target.qualname} duration={time.time() - start:.2f}s")
            ctx.recorder.record(step_idx, request_snapshot, response, meta)
            return response

        return _call_async()

    start = time.time()
    try:
        response = original(*call_args, **call_kwargs)
    finally:
        _debug_log(ctx, f"[step {step_idx}] exit target={target.qualname} duration={time.time() - start:.2f}s")
    ctx.recorder.record(step_idx, request_snapshot, response, meta)
    return response


def _iter_candidate_targets(client: Any) -> list[PatchTarget]:
    candidates: list[PatchTarget] = []
    for name in dir(client):
        if name.startswith("_"):
            continue
        if not any(k in name.lower() for k in ("create", "complete", "chat", "call")):
            continue
        try:
            func = getattr(client, name)
        except Exception:
            continue
        if not callable(func):
            continue
        sig = _safe_signature(func)
        if sig is None:
            continue
        if not any(p in sig.parameters for p in MESSAGE_PARAM_NAMES):
            has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if not has_var_kwargs:
                continue
        candidates.append(PatchTarget(container=client, attr_name=name, func=func, qualname=f"{client.__class__.__name__}.{name}"))
    return candidates


def _fallback_openai_targets() -> list[PatchTarget]:
    targets: list[PatchTarget] = []
    try:
        import openai
        chat_mod = __import__("openai.resources.chat.completions", fromlist=["Completions", "AsyncCompletions"])
        for cls_name in ("Completions", "AsyncCompletions"):
            cls = getattr(chat_mod, cls_name, None)
            if cls is None:
                continue
            func = getattr(cls, "create", None)
            if func is None:
                continue
            targets.append(PatchTarget(container=cls, attr_name="create", func=func, qualname=f"openai.{cls_name}.create"))
    except Exception:
        pass
    return targets


def install_llm_patch(client: Any, ctx: LLMPatchContext) -> PatchSession:
    session = PatchSession()
    targets = _iter_candidate_targets(client)
    if not targets:
        targets = _fallback_openai_targets()
    if not targets:
        raise RuntimeError("No LLM call targets found to patch in GAIA runtime.")

    for target in targets:
        wrapper = _wrap_callable(target, ctx)
        original = getattr(target.container, target.attr_name)
        setattr(target.container, target.attr_name, wrapper)
        session.patched.append((target, original))
        _debug_log(ctx, f"[patch] installed target={target.qualname}")

    return session
