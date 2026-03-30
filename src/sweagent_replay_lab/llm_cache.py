from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .utils import ensure_dir, stable_hash, stable_replay_hash, to_jsonable, utcnow_iso


@dataclass
class LLMEvent:
    step_idx: int
    time: str
    request: Any
    request_hash: str
    response: Any
    response_hash: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        payload = {
            "step_idx": self.step_idx,
            "time": self.time,
            "request": to_jsonable(self.request),
            "request_hash": self.request_hash,
            "response": to_jsonable(self.response),
            "response_hash": self.response_hash,
            "meta": to_jsonable(self.meta),
        }
        return json.dumps(payload, ensure_ascii=True)


class LLMRecorder:
    """Append-only JSONL recorder for LLM calls."""

    def __init__(self, path: Path) -> None:
        ensure_dir(path.parent)
        self.path = path

    def record(self, step_idx: int, request: Any, response: Any, meta: dict[str, Any]):
        request_jsonable = to_jsonable(request)
        response_jsonable = to_jsonable(response)
        event = LLMEvent(
            step_idx=step_idx,
            time=utcnow_iso(),
            request=request_jsonable,
            request_hash=stable_replay_hash(request_jsonable),
            response=response_jsonable,
            response_hash=stable_hash(response_jsonable),
            meta=meta,
        )
        with self.path.open("a", encoding="utf-8") as f:
            f.write(event.to_json())
            f.write("\n")
        return event


@dataclass
class MismatchDetail:
    step_idx: int
    expected_request_hash: str
    actual_request_hash: str
    expected_request: Any
    actual_request: Any
    note: str


class LLMReplaySource:
    """
    Load recorded events and provide step-indexed access with validation.
    """

    def __init__(self, record_path: Path) -> None:
        self.record_path = record_path
        self.events: dict[int, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.record_path.exists():
            raise FileNotFoundError(f"Missing record file: {self.record_path}")
        with self.record_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL at {self.record_path}:{line_no}"
                    ) from exc
                step_idx = int(payload["step_idx"])
                self.events[step_idx] = payload

    def get(self, step_idx: int) -> dict[str, Any]:
        if step_idx not in self.events:
            raise KeyError(
                f"Recorded step {step_idx} not found in {self.record_path} "
                f"(available steps: {sorted(self.events)[:10]} ...)"
            )
        return self.events[step_idx]

    def validate_request(self, step_idx: int, request: Any) -> MismatchDetail | None:
        expected = self.get(step_idx)
        expected_request = expected.get("request")
        expected_hash = stable_replay_hash(expected_request)
        actual_request = to_jsonable(request)
        actual_hash = stable_replay_hash(actual_request)
        if expected_hash and expected_hash != actual_hash:
            return MismatchDetail(
                step_idx=step_idx,
                expected_request_hash=expected_hash,
                actual_request_hash=actual_hash,
                expected_request=expected_request,
                actual_request=actual_request,
                note="request_hash_mismatch",
            )
        return None
