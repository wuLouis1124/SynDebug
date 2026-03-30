from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional


class DebuggerMode(str, Enum):
    OFF = "off"
    RECORD = "record"
    REPLAY = "replay"


@dataclass
class DebuggerConfig:
    """Configuration for debugger.

    Record and replay are expected to run in separate processes.
    """

    mode: DebuggerMode = DebuggerMode.OFF

    # Output root directory. Recorder/Replayer will create subdirs below.
    runs_root: Path = Path("runs")

    # Optional run id; if None, a timestamp-based id will be generated.
    run_id: Optional[str] = None

    # When replaying, load record artifacts from this directory.
    record_dir: Optional[Path] = None

    # Cutoff timestamp in *AGDebugger semantics* (counts send/publish/response).
    cutoff_timestamp: Optional[int] = None

    # Optional intervention when replaying: inject a new input message after loading the cutoff checkpoint.
    #
    # Only the "inject as input" workflow is supported (we do NOT edit/override the recorded cutoff event).
    input_message_path: Optional[Path] = None
    input_message_content: Optional[str] = None

    # Extra metadata to persist alongside artifacts.
    meta: Optional[Dict[str, Any]] = None
