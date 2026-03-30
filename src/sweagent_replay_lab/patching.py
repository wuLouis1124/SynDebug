from __future__ import annotations

import importlib
import inspect
import os
import pkgutil
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .inject import InjectionConfig, perform_injection
from .llm_cache import LLMRecorder, LLMReplaySource, MismatchDetail
from .utils import (
    as_attrdict,
    recursion_guard,
    stable_replay_hash,
    to_jsonable,
    utcnow_iso,
)


KEYWORDS = [
    "chat.completions",
    "chat_completion",
    "completion(",
    "litellm",
    "openai",
]
MESSAGE_PARAM_NAMES = [
    "messages",
    "msgs",
    "chat_messages",
    "prompt_messages",
    # SWE-agent uses `history` for model.query; treat it as messages for logging.
    "history",
]
TEMP_PARAM_NAMES = ["temperature", "temp"]
EXCLUDED_NAME_FRAGMENTS = ["hook", "on_model_query"]


@dataclass
class PatchTarget:
    container: Any
    attr_name: str
    func: Callable[..., Any]
    module_name: str
    qualname: str
    score: int
    reason: str

    @property
    def full_name(self) -> str:
        return f"{self.module_name}.{self.qualname}"


@dataclass
class PatchedTarget:
    target: PatchTarget
    original: Callable[..., Any]


@dataclass
class PatchSession:
    patched: list[PatchedTarget] = field(default_factory=list)

    def restore(self) -> None:
        for item in reversed(self.patched):
            setattr(item.target.container, item.target.attr_name, item.original)


@dataclass
class PatchContext:
    mode: str
    run_id: str
    mode_dir: Path
    recorder: LLMRecorder
    injection_dir: Path | None = None
    inject_step: int | None = None
    injection: InjectionConfig = field(default_factory=InjectionConfig)
    replay_source: LLMReplaySource | None = None
    step_idx: int = 0
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    temperature_overrides: list[dict[str, Any]] = field(default_factory=list)
    injection_reports: list[dict[str, Any]] = field(default_factory=list)
    patched_targets: list[dict[str, Any]] = field(default_factory=list)
    debug_log_path: Path | None = None

    def next_step(self) -> int:
        self.step_idx += 1
        return self.step_idx

    def note_mismatch(self, mismatch: MismatchDetail) -> None:
        self.mismatches.append(
            {
                "step_idx": mismatch.step_idx,
                "expected_request_hash": mismatch.expected_request_hash,
                "actual_request_hash": mismatch.actual_request_hash,
                "expected_request": mismatch.expected_request,
                "actual_request": mismatch.actual_request,
                "note": mismatch.note,
            }
        )

    def note_temperature_override(
        self, *, step_idx: int, original: Any, overridden: Any, where: str
    ) -> None:
        self.temperature_overrides.append(
            {
                "step_idx": step_idx,
                "time": utcnow_iso(),
                "original_temperature": original,
                "overridden_temperature": overridden,
                "location": where,
            }
        )

    def note_injection(self, report: dict[str, Any]) -> None:
        self.injection_reports.append(report)


def _safe_getsource(func: Callable[..., Any]) -> str:
    try:
        return inspect.getsource(func)
    except Exception:
        return ""


def _debug_log(ctx: PatchContext, message: str) -> None:
    if not ctx.debug_log_path:
        return
    try:
        ctx.debug_log_path.parent.mkdir(parents=True, exist_ok=True)
        with ctx.debug_log_path.open("a", encoding="utf-8") as f:
            f.write(f"{utcnow_iso()} {message}\n")
    except Exception:
        # Debug logging should never crash the run.
        return


def _score_candidate(
    *, module_name: str, func: Callable[..., Any], source: str, reason: str
) -> int:
    score = 0
    sig: inspect.Signature | None
    try:
        sig = inspect.signature(func)
    except Exception:
        sig = None
    if sig:
        params = set(sig.parameters)
        if any(name in params for name in MESSAGE_PARAM_NAMES):
            score += 12
        if any(name in params for name in TEMP_PARAM_NAMES):
            score += 4
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            score += 2
    lower_src = source.lower()
    keyword_hits = sum(1 for kw in KEYWORDS if kw.lower() in lower_src)
    if keyword_hits:
        score += 6 * keyword_hits
    lower_mod = module_name.lower()
    if "llm" in lower_mod or "model" in lower_mod or "openai" in lower_mod:
        score += 3
    if reason:
        score += 1
    return score


def _has_llm_keyword(source: str) -> bool:
    lower_src = source.lower()
    return any(kw.lower() in lower_src for kw in KEYWORDS)


def _is_excluded(module_name: str, qualname: str, attr_name: str) -> bool:
    text = f"{module_name}.{qualname}.{attr_name}".lower()
    return any(fragment in text for fragment in EXCLUDED_NAME_FRAGMENTS)


def _iter_sweagent_modules() -> list[types.ModuleType]:
    sweagent = importlib.import_module("sweagent")
    modules: list[types.ModuleType] = [sweagent]
    if not hasattr(sweagent, "__path__"):
        return modules
    prefix = f"{sweagent.__name__}."
    for modinfo in pkgutil.walk_packages(sweagent.__path__, prefix=prefix):
        name = modinfo.name
        try:
            modules.append(importlib.import_module(name))
        except Exception:
            # Some modules may require optional dependencies. We skip them.
            continue
    return modules


def _collect_candidates_from_module(mod: types.ModuleType) -> list[PatchTarget]:
    targets: list[PatchTarget] = []
    module_name = mod.__name__
    for name, obj in inspect.getmembers(mod):
        if inspect.isfunction(obj):
            if _is_excluded(module_name, obj.__qualname__, name):
                continue
            source = _safe_getsource(obj)
            if not _has_llm_keyword(source):
                continue
            score = _score_candidate(
                module_name=module_name, func=obj, source=source, reason="function"
            )
            if score >= 12:
                targets.append(
                    PatchTarget(
                        container=mod,
                        attr_name=name,
                        func=obj,
                        module_name=module_name,
                        qualname=obj.__qualname__,
                        score=score,
                        reason="module_function",
                    )
                )
        elif inspect.isclass(obj):
            for meth_name, meth in inspect.getmembers(obj, predicate=inspect.isfunction):
                if _is_excluded(module_name, meth.__qualname__, meth_name):
                    continue
                source = _safe_getsource(meth)
                if not _has_llm_keyword(source):
                    continue
                score = _score_candidate(
                    module_name=module_name,
                    func=meth,
                    source=source,
                    reason=f"class:{obj.__name__}",
                )
                if score >= 14:
                    targets.append(
                        PatchTarget(
                            container=obj,
                            attr_name=meth_name,
                            func=meth,
                            module_name=module_name,
                            qualname=f"{obj.__name__}.{meth.__name__}",
                            score=score,
                            reason="class_method",
                        )
                    )
    return targets


def discover_patch_targets() -> list[PatchTarget]:
    """
    Discover likely LLM call sites inside sweagent* modules.

    We scan modules, inspect source, and rank candidates based on a scoring
    heuristic. This trades some upfront import cost for compatibility across
    different versions of SWE-agent.
    """
    modules = _iter_sweagent_modules()
    candidates: list[PatchTarget] = []
    for mod in modules:
        candidates.extend(_collect_candidates_from_module(mod))
    candidates.sort(key=lambda t: t.score, reverse=True)
    # Patch only the top few candidates to reduce risk of broad side effects.
    return candidates[:6]


def discover_external_targets() -> list[PatchTarget]:
    """
    Fallback patch targets in external LLM libraries (litellm / openai).
    """
    targets: list[PatchTarget] = []

    def _maybe_add(container: Any, attr_name: str, reason: str) -> None:
        try:
            func = getattr(container, attr_name)
        except Exception:
            return
        if not callable(func):
            return
        module_name = getattr(container, "__module__", container.__class__.__module__)
        qualname = getattr(func, "__qualname__", attr_name)
        source = _safe_getsource(func)
        score = _score_candidate(
            module_name=module_name, func=func, source=source, reason=reason
        )
        targets.append(
            PatchTarget(
                container=container,
                attr_name=attr_name,
                func=func,
                module_name=module_name,
                qualname=qualname,
                score=score or 10,
                reason=reason,
            )
        )

    # litellm
    try:
        litellm = importlib.import_module("litellm")
        for name in ["completion", "acompletion", "chat_completion"]:
            _maybe_add(litellm, name, reason="litellm")
    except Exception:
        pass

    # openai v1 client internals
    try:
        chat_mod = importlib.import_module("openai.resources.chat.completions")
        for cls_name in ["Completions", "AsyncCompletions"]:
            cls = getattr(chat_mod, cls_name, None)
            if cls is not None:
                _maybe_add(cls, "create", reason=f"openai:{cls_name}")
    except Exception:
        pass

    targets.sort(key=lambda t: t.score, reverse=True)
    return targets[:6]


def _bind_arguments(func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]):
    try:
        sig = inspect.signature(func)
        bound = sig.bind_partial(*args, **kwargs)
        return sig, bound
    except Exception:
        return None, None


def _find_messages(
    sig: inspect.Signature | None,
    bound: inspect.BoundArguments | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[list[Any] | None, Callable[[list[Any]], None] | None, str]:
    # 1) Named parameters in the signature.
    if bound and sig:
        for name in MESSAGE_PARAM_NAMES:
            if name in bound.arguments:
                value = bound.arguments[name]
                if isinstance(value, list):
                    def setter(new_messages: list[Any], *, _name=name) -> None:
                        bound.arguments[_name] = new_messages

                    return value, setter, f"param:{name}"
        # 2) Nested objects in bound arguments.
        for name, value in bound.arguments.items():
            if isinstance(value, dict) and isinstance(value.get("messages"), list):
                def setter(new_messages: list[Any], *, _value=value) -> None:
                    _value["messages"] = new_messages

                return value["messages"], setter, f"dict:{name}.messages"
            if hasattr(value, "messages") and isinstance(getattr(value, "messages"), list):
                def setter(new_messages: list[Any], *, _value=value) -> None:
                    setattr(_value, "messages", new_messages)

                return getattr(value, "messages"), setter, f"attr:{name}.messages"

    # 3) Fallback: kwargs.
    if isinstance(kwargs.get("messages"), list):
        def setter(new_messages: list[Any]) -> None:
            kwargs["messages"] = new_messages

        return kwargs["messages"], setter, "kwargs:messages"

    # 4) Fallback: any dict-like arg with messages.
    for idx, value in enumerate(args):
        if isinstance(value, dict) and isinstance(value.get("messages"), list):
            def setter(new_messages: list[Any], *, _value=value) -> None:
                _value["messages"] = new_messages

            return value["messages"], setter, f"args[{idx}].messages"

    return None, None, "not_found"


def _override_temperature(
    sig: inspect.Signature | None,
    bound: inspect.BoundArguments | None,
    kwargs: dict[str, Any],
    *,
    ctx: PatchContext,
    step_idx: int,
    where: str,
) -> None:
    forced_temperature = _forced_temperature()

    def _set_temp(container: dict[str, Any], key: str, location: str) -> None:
        original = container.get(key)
        if original != forced_temperature:
            container[key] = forced_temperature
            ctx.note_temperature_override(
                step_idx=step_idx,
                original=original,
                overridden=forced_temperature,
                where=location,
            )

    # 1) Direct parameter.
    if bound and sig:
        params = sig.parameters
        for name in TEMP_PARAM_NAMES:
            if name in bound.arguments:
                original = bound.arguments[name]
                if original != forced_temperature:
                    bound.arguments[name] = forced_temperature
                    ctx.note_temperature_override(
                        step_idx=step_idx,
                        original=original,
                        overridden=forced_temperature,
                        where=f"{where}:param:{name}",
                    )
                return
        # 2) In **kwargs parameters.
        has_var_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if has_var_kwargs:
            if "temperature" in kwargs:
                _set_temp(kwargs, "temperature", f"{where}:kwargs:temperature")
            else:
                kwargs["temperature"] = forced_temperature
                ctx.note_temperature_override(
                    step_idx=step_idx,
                    original=None,
                    overridden=forced_temperature,
                    where=f"{where}:kwargs:new",
                )
            return

        # 3) Nested dict arguments.
        for name, value in bound.arguments.items():
            if isinstance(value, dict) and "temperature" in value:
                _set_temp(value, "temperature", f"{where}:dict:{name}.temperature")
                return

    # 3) Raw kwargs fallback.
    if "temperature" in kwargs:
        _set_temp(kwargs, "temperature", f"{where}:kwargs:temperature")


def _forced_temperature() -> float:
    raw = str(os.getenv("SWEAGENT_REPLAY_FORCE_TEMPERATURE", "0")).strip()
    try:
        return float(raw)
    except ValueError:
        return 0.0


def _reconstruct_call(
    sig: inspect.Signature | None,
    bound: inspect.BoundArguments | None,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if bound is None or sig is None:
        return args, kwargs
    return bound.args, bound.kwargs


def _build_request_snapshot(
    *,
    func: Callable[..., Any],
    sig: inspect.Signature | None,
    bound: inspect.BoundArguments | None,
    messages: list[Any] | None,
    message_location: str,
) -> dict[str, Any]:
    arguments = bound.arguments if bound else {}
    params = dict(arguments)
    # Avoid serializing the bound `self` object (can be huge / recursive).
    params.pop("self", None)
    for key in list(params):
        if key in MESSAGE_PARAM_NAMES:
            params.pop(key, None)
    snapshot = {
        "function": f"{func.__module__}.{func.__qualname__}",
        "message_location": message_location,
        "messages": to_jsonable(messages) if messages is not None else None,
        "params": to_jsonable(params),
    }
    # Include a small amount of signature information for debugging.
    if sig:
        snapshot["signature"] = str(sig)
    return snapshot


def _wrap_callable(target: PatchTarget, ctx: PatchContext) -> Callable[..., Any]:
    original = target.func
    is_async = inspect.iscoroutinefunction(original)

    async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
        with recursion_guard() as depth:
            if depth > 0:
                return await original(*args, **kwargs)
            step_idx = ctx.next_step()
            _debug_log(
                ctx,
                f"[step {step_idx}] wrapper_enter target={target.full_name} async=True",
            )
            return await _handle_call(
                step_idx=step_idx,
                target=target,
                ctx=ctx,
                original=original,
                args=args,
                kwargs=kwargs,
                is_async=True,
            )

    def _sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        with recursion_guard() as depth:
            if depth > 0:
                return original(*args, **kwargs)
            step_idx = ctx.next_step()
            _debug_log(
                ctx,
                f"[step {step_idx}] wrapper_enter target={target.full_name} async=False",
            )
            return _handle_call(
                step_idx=step_idx,
                target=target,
                ctx=ctx,
                original=original,
                args=args,
                kwargs=kwargs,
                is_async=False,
            )

    wrapper = _async_wrapper if is_async else _sync_wrapper
    wrapper.__name__ = getattr(original, "__name__", target.attr_name)
    wrapper.__qualname__ = getattr(original, "__qualname__", target.qualname)
    wrapper.__doc__ = getattr(original, "__doc__", None)
    wrapper.__wrapped__ = original  # type: ignore[attr-defined]
    return wrapper


def _replay_response(payload: dict[str, Any]) -> Any:
    response = payload.get("response")
    return as_attrdict(response)


def _handle_call(
    *,
    step_idx: int,
    target: PatchTarget,
    ctx: PatchContext,
    original: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    is_async: bool,
) -> Any:
    sig, bound = _bind_arguments(original, args, kwargs)
    messages, set_messages, message_location = _find_messages(sig, bound, args, kwargs)

    # Temperature is forced to 0 for determinism. This happens before hashing.
    _override_temperature(
        sig, bound, kwargs, ctx=ctx, step_idx=step_idx, where=target.full_name
    )

    # Apply injection exactly at the inject_step, before calling the model.
    injection_report: dict[str, Any] | None = None
    if (
        ctx.mode == "replay"
        and ctx.inject_step is not None
        and step_idx == int(ctx.inject_step)
        and messages is not None
        and set_messages is not None
    ):
        injection_dir = ctx.injection_dir or ctx.mode_dir
        injected_messages, injection_report = perform_injection(
            messages=messages,
            config=ctx.injection,
            replay_dir=injection_dir,
            step_idx=step_idx,
        )
        set_messages(injected_messages)
        messages = injected_messages
        ctx.note_injection(injection_report)

    request_snapshot = _build_request_snapshot(
        func=original,
        sig=sig,
        bound=bound,
        messages=messages,
        message_location=message_location,
    )
    request_hash = stable_replay_hash(request_snapshot)
    message_count = len(messages) if messages is not None else 0
    _debug_log(
        ctx,
        (
            f"[step {step_idx}] enter target={target.full_name} "
            f"mode={ctx.mode} messages={message_count} location={message_location} "
            f"hash={request_hash[:12]}"
        ),
    )

    if ctx.mode == "replay" and ctx.replay_source and ctx.inject_step:
        inject_step = int(ctx.inject_step)
        if step_idx < inject_step:
            mismatch = ctx.replay_source.validate_request(step_idx, request_snapshot)
            meta = {
                "mode": ctx.mode,
                "target": target.full_name,
                "replayed_from_record": True,
                "request_hash": request_hash,
                "mismatch": bool(mismatch),
            }
            if mismatch:
                ctx.note_mismatch(mismatch)
                meta["mismatch_detail"] = {
                    "expected_request_hash": mismatch.expected_request_hash,
                    "actual_request_hash": mismatch.actual_request_hash,
                }
            recorded = ctx.replay_source.get(step_idx)
            response_obj = _replay_response(recorded)
            ctx.recorder.record(step_idx, request_snapshot, recorded.get("response"), meta)
            _debug_log(
                ctx,
                f"[step {step_idx}] replay_return target={target.full_name} mismatch={bool(mismatch)}",
            )
            return response_obj

    call_args, call_kwargs = _reconstruct_call(sig, bound, args, kwargs)

    meta = {
        "mode": ctx.mode,
        "target": target.full_name,
        "request_hash": request_hash,
        "injection_applied": bool(injection_report),
    }

    if is_async:
        async def _call_async() -> Any:
            start = time.time()
            try:
                response = await original(*call_args, **call_kwargs)
            except Exception as exc:  # noqa: BLE001
                _debug_log(
                    ctx,
                    f"[step {step_idx}] exception target={target.full_name} err={exc!r}",
                )
                raise
            finally:
                duration = time.time() - start
                _debug_log(
                    ctx,
                    f"[step {step_idx}] exit target={target.full_name} duration={duration:.2f}s",
                )
            ctx.recorder.record(step_idx, request_snapshot, response, meta)
            return response

        return _call_async()

    start = time.time()
    try:
        response = original(*call_args, **call_kwargs)
    except Exception as exc:  # noqa: BLE001
        _debug_log(ctx, f"[step {step_idx}] exception target={target.full_name} err={exc!r}")
        raise
    finally:
        duration = time.time() - start
        _debug_log(
            ctx,
            f"[step {step_idx}] exit target={target.full_name} duration={duration:.2f}s",
        )
    ctx.recorder.record(step_idx, request_snapshot, response, meta)
    return response


def patch_llm_calls(ctx: PatchContext, preferred_targets: list[str] | None = None) -> PatchSession:
    """
    Discover and monkeypatch likely LLM call sites.

    The primary strategy is to patch SWE-agent internals. If discovery yields no
    candidates, we patch external libraries as a fallback so the prototype can
    still function.
    """
    session = PatchSession()

    try:
        internal_targets = discover_patch_targets()
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Could not import sweagent. Install SWE-agent in this environment first."
        ) from exc

    external_targets = discover_external_targets()

    # Combine targets while preserving order and de-duplicating by full name.
    targets: list[PatchTarget] = []
    seen: set[str] = set()
    for collection in (internal_targets, external_targets):
        for target in collection:
            if target.full_name in seen:
                continue
            targets.append(target)
            seen.add(target.full_name)

    preferred_set = {t for t in (preferred_targets or []) if t}
    if preferred_set:
        preferred_matches = [t for t in targets if t.full_name in preferred_set]
        if preferred_matches:
            targets = preferred_matches

    used_fallback = not internal_targets and bool(external_targets)

    if not targets:
        raise RuntimeError(
            "Failed to discover any LLM call sites to patch. "
            "Consider installing litellm/openai and verifying SWE-agent version."
        )

    for target in targets:
        wrapper = _wrap_callable(target, ctx)
        original = getattr(target.container, target.attr_name)
        setattr(target.container, target.attr_name, wrapper)
        session.patched.append(PatchedTarget(target=target, original=original))
        ctx.patched_targets.append(
            {
                "target": target.full_name,
                "score": target.score,
                "reason": target.reason,
                "fallback": used_fallback,
            }
        )
        _debug_log(
            ctx,
            (
                f"[patch] installed target={target.full_name} "
                f"score={target.score} reason={target.reason} fallback={used_fallback}"
            ),
        )

    return session
