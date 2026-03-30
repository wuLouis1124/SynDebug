from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from autogen_core import SingleThreadedAgentRuntime

from .config import DebuggerConfig
from .intervention import DebuggerInterventionHandler
from .store import default_artifact_paths, make_run_id, save_json, save_pickle
from .fs_tracker import FileDiffTracker
from .types import PersistedRun, TimeStampedMessage
from .hooks import extract_runtime


@dataclass
class DebuggerRecorder:
    """Records (history, checkpoints) for a single run.

    Usage:
      recorder = DebuggerRecorder(cfg)
      recorder.attach(team_or_runtime)
      ... run your team ...
      recorder.finalize()
    """

    cfg: DebuggerConfig

    # in-memory state
    history: list[TimeStampedMessage] = None  # type: ignore
    checkpoints: Dict[int, Any] = None  # type: ignore

    _handler: DebuggerInterventionHandler | None = None
    _runtime: SingleThreadedAgentRuntime | None = None
    _run_dir: Path | None = None
    _fs_tracker: FileDiffTracker | None = None

    def __post_init__(self) -> None:
        self.history = []
        self.checkpoints = {}

    @property
    def run_dir(self) -> Path:
        if self._run_dir is None:
            rid = self.cfg.run_id or make_run_id("record")
            self._run_dir = (self.cfg.runs_root / rid / "record").absolute()
        return self._run_dir

    def current_timestamp(self) -> int | None:
        if self._handler is None:
            return None
        return self._handler.timestamp_counter.get()

    def history_length(self) -> int:
        return len(self.history)

    def attach(self, team_or_runtime: Any) -> None:
        """Attach the intervention handler to the runtime."""

        rt = team_or_runtime
        if not isinstance(team_or_runtime, SingleThreadedAgentRuntime):
            rt = extract_runtime(team_or_runtime)
        if rt is None:
            raise RuntimeError("Unable to extract runtime from team. Please attach using the runtime object.")

        self._runtime = rt

        async def checkpoint_func(timestamp: int) -> None:
            assert self._runtime is not None
            checkpoint = await self._runtime.save_state()
            self.checkpoints[timestamp] = checkpoint
            if self._fs_tracker is not None:
                self._fs_tracker.snapshot(timestamp)

        self._handler = DebuggerInterventionHandler(checkpoint_func=checkpoint_func, history=self.history)

        # attach like AGDebugger
        if getattr(rt, "_intervention_handlers", None) is None:
            rt._intervention_handlers = []  # type: ignore
        rt._intervention_handlers.append(self._handler)  # type: ignore

    def set_fs_root(self, root: Path) -> None:
        self._fs_tracker = FileDiffTracker(Path(root))

    def finalize(self) -> PersistedRun:
        """Persist history + checkpoints to disk."""
        meta_path, hist_path, ckpt_path = default_artifact_paths(self.run_dir)

        meta: Dict[str, Any] = {
            "mode": "record",
            "run_dir": str(self.run_dir),
        }
        if self.cfg.meta:
            meta.update(self.cfg.meta)

        save_json(meta_path, meta)
        save_pickle(hist_path, self.history)
        save_pickle(ckpt_path, self.checkpoints)
        if self._fs_tracker is not None:
            fs_path = self.run_dir / "fs_diffs.pickle"
            save_pickle(fs_path, self._fs_tracker.diffs)

        return PersistedRun(meta=meta, history=self.history, checkpoints=self.checkpoints)
