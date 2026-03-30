"""Minimal replay debugger for AutoGen AgentChat teams.

Design mirrors microsoft/agdebugger (backend pieces):
- InterventionHandler that checkpoints runtime state at each message event.
- History + checkpoints persisted as pickle.
- Replay loads checkpoint at timestamp t and re-injects the original message event at t.

This package is intentionally UI-free (no FastAPI) and is meant to be embedded into
an existing runner (e.g., Magentic-One on GAIA).
"""

from .config import DebuggerConfig, DebuggerMode
from .types import (
    AGEPublishMessage,
    AGESendMessage,
    AGEResponseMessage,
    TimeStampedMessage,
    ReplaySpec,
)
from .recorder import DebuggerRecorder
from .replayer import DebuggerReplayer
from .hooks import extract_runtime, ensure_team_initialized

__all__ = [
    "DebuggerConfig",
    "DebuggerMode",
    "AGEPublishMessage",
    "AGESendMessage",
    "AGEResponseMessage",
    "TimeStampedMessage",
    "ReplaySpec",
    "DebuggerRecorder",
    "DebuggerReplayer",
    "extract_runtime",
    "ensure_team_initialized",
]
