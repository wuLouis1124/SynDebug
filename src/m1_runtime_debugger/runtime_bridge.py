from __future__ import annotations

from typing import Any

_ACTIVE_BACKEND: Any | None = None


def set_active_backend(backend: Any | None) -> None:
    global _ACTIVE_BACKEND
    _ACTIVE_BACKEND = backend


def get_active_backend() -> Any | None:
    return _ACTIVE_BACKEND


def snapshot_runtime_state() -> dict[str, int | None]:
    backend = _ACTIVE_BACKEND
    if backend is None:
        return {
            "runtime_ts_prev": None,
            "runtime_ts_next": None,
            "history_len": None,
        }

    try:
        handler = backend.intervention_handler
        history = getattr(handler, "history", []) or []
        ts_next = None
        try:
            ts_next = handler.timestamp_counter.get()
        except Exception:
            ts_next = None
        ts_prev = None
        if history:
            try:
                ts_prev = getattr(history[-1], "timestamp", None)
            except Exception:
                ts_prev = None
        return {
            "runtime_ts_prev": ts_prev,
            "runtime_ts_next": ts_next,
            "history_len": len(history),
        }
    except Exception:
        return {
            "runtime_ts_prev": None,
            "runtime_ts_next": None,
            "history_len": None,
        }
