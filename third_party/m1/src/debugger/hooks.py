from __future__ import annotations

import inspect
from typing import Any, Optional


def extract_runtime(team: Any):
    """Best-effort extraction of runtime from a Team-like object."""
    for attr in ("_runtime", "runtime", "_agent_runtime", "agent_runtime"):
        rt = getattr(team, attr, None)
        if rt is not None:
            return rt

    for inner_attr in ("team", "_team"):
        inner = getattr(team, inner_attr, None)
        if inner is not None:
            rt = extract_runtime(inner)
            if rt is not None:
                return rt

    return None


def _runtime_has_factories_or_agents(rt: Any) -> bool:
    """Detect whether runtime already has registered factories/agents."""
    for attr in ("_agent_factories", "agent_factories", "_agents", "agents"):
        d = getattr(rt, attr, None)
        if isinstance(d, dict) and len(d) > 0:
            return True
    return False


async def _maybe_call_init(obj: Any, rt: Optional[Any]) -> bool:
    """
    Try init hooks in a way that is:
    - compatible with signature changes across versions
    - idempotent: if already initialized, don't crash on 'already exists'
    """
    for name in ("_init", "init", "initialize"):
        fn = getattr(obj, name, None)
        if not callable(fn):
            continue

        # Try no-arg first, then fn(rt)
        tried = False
        for args in ((), (rt,) if rt is not None else None):
            if args is None:
                continue
            tried = True
            try:
                res = fn(*args)
                if inspect.isawaitable(res):
                    await res
                return True
            except TypeError:
                # signature mismatch -> try next
                continue
            except ValueError as e:
                # IMPORTANT: make init idempotent
                # AutoGen runtime raises ValueError("Agent with type ... already exists.")
                if "already exists" in str(e):
                    return True
                raise

        if tried:
            return True

    return False


async def ensure_team_initialized(team: Any) -> None:
    """
    Ensure team is initialized enough for replay.
    Must be idempotent: do NOT re-register factories if they already exist.
    """
    # Unwrap common wrappers
    inner = getattr(team, "_team", None) or getattr(team, "team", None)
    if inner is not None:
        team = inner

    # If team exposes an initialized flag, trust it
    for flag in ("_initialized", "_is_initialized", "initialized", "is_initialized"):
        v = getattr(team, flag, None)
        if isinstance(v, bool) and v:
            return

    rt = extract_runtime(team)
    if rt is not None and _runtime_has_factories_or_agents(rt):
        # Already initialized enough — DO NOT call _init again
        return

    # If runtime doesn't exist or is empty, call init hooks
    await _maybe_call_init(team, None)

    rt = extract_runtime(team)
    if rt is not None and _runtime_has_factories_or_agents(rt):
        return

    if rt is not None:
        await _maybe_call_init(team, rt)
