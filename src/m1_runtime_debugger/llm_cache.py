from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any


def utcnow_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json_default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json")
        except Exception:
            try:
                return obj.model_dump()
            except Exception:
                pass
    if hasattr(obj, "dict"):
        try:
            return obj.dict()
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        try:
            return vars(obj)
        except Exception:
            pass
    return repr(obj)


def to_jsonable(obj: Any) -> Any:
    try:
        return json.loads(json.dumps(obj, default=_json_default, ensure_ascii=False))
    except Exception:
        try:
            return json.loads(json.dumps(_json_default(obj), ensure_ascii=False))
        except Exception:
            return repr(obj)


def stable_hash(obj: Any) -> str:
    payload = json.dumps(to_jsonable(obj), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMRecorder:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, step_idx: int, request: Any, response: Any, meta: dict[str, Any]) -> dict[str, Any]:
        req = to_jsonable(request)
        resp = to_jsonable(response)
        event = {
            "step_idx": step_idx,
            "time": utcnow_iso(),
            "request": req,
            "request_hash": stable_hash(req),
            "response": resp,
            "response_hash": stable_hash(resp),
            "meta": to_jsonable(meta),
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False))
            f.write("\n")
        return event


class MismatchDetail:
    def __init__(self, *, step_idx: int, expected_request_hash: str, actual_request_hash: str, expected_request: Any, actual_request: Any, note: str) -> None:
        self.step_idx = step_idx
        self.expected_request_hash = expected_request_hash
        self.actual_request_hash = actual_request_hash
        self.expected_request = expected_request
        self.actual_request = actual_request
        self.note = note


class LLMReplaySource:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._rows: dict[int, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"LLM record not found: {self.path}")
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                try:
                    step_idx = int(row["step_idx"])
                except Exception:
                    continue
                self._rows[step_idx] = row

    def get(self, step_idx: int) -> dict[str, Any]:
        row = self._rows.get(int(step_idx))
        if row is None:
            raise KeyError(f"No LLM record for step {step_idx}")
        return row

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
