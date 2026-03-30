from __future__ import annotations

import json
import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


def utcnow_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]

    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        try:
            return to_jsonable(model_dump())
        except Exception:
            pass

    dict_method = getattr(obj, "dict", None)
    if callable(dict_method):
        try:
            return to_jsonable(dict_method())
        except Exception:
            pass

    if hasattr(obj, "__dict__"):
        try:
            return {str(k): to_jsonable(v) for k, v in vars(obj).items() if not k.startswith("_")}
        except Exception:
            pass

    return repr(obj)


def stable_hash(obj: Any) -> str:
    payload = json.dumps(to_jsonable(obj), sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
            "step": f"step{max(0, int(self.step_idx) - 1)}",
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
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, step_idx: int, request: Any, response: Any, meta: dict[str, Any]) -> LLMEvent:
        req = to_jsonable(request)
        resp = to_jsonable(response)
        event = LLMEvent(
            step_idx=step_idx,
            time=utcnow_iso(),
            request=req,
            request_hash=stable_hash(req),
            response=resp,
            response_hash=stable_hash(resp),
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
    def __init__(self, record_path: Path) -> None:
        self.record_path = Path(record_path)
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
                    raise ValueError(f"Invalid JSONL at {self.record_path}:{line_no}") from exc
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
        expected_hash = str(expected.get("request_hash", ""))
        actual_request = to_jsonable(request)
        actual_hash = stable_hash(actual_request)
        if expected_hash and expected_hash != actual_hash:
            return MismatchDetail(
                step_idx=step_idx,
                expected_request_hash=expected_hash,
                actual_request_hash=actual_hash,
                expected_request=expected.get("request"),
                actual_request=actual_request,
                note="request_hash_mismatch",
            )
        return None
