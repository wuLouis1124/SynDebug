from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set

from autogen_core import AgentId, AgentType, TopicId
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams._group_chat._events import GroupChatStart

from .config import DebuggerConfig
from .hooks import extract_runtime
from .serialization import deserialize
from .fs_tracker import restore_fs_state
from .store import default_artifact_paths, load_json, load_pickle
from .types import AGEPublishMessage, AGEResponseMessage, AGESendMessage, ReplaySpec, TimeStampedMessage

_RE_UUID = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def _strip_suffix_uuid(s: str) -> str:
    if "_" not in s:
        return s
    base, maybe_uuid = s.rsplit("_", 1)
    return base if _RE_UUID.fullmatch(maybe_uuid) else s


def _replace_suffix_uuid(s: str, new_uuid: str) -> str:
    if "_" not in s:
        return f"{s}_{new_uuid}"
    base, maybe_uuid = s.rsplit("_", 1)
    return f"{base}_{new_uuid}" if _RE_UUID.fullmatch(maybe_uuid) else f"{s}_{new_uuid}"


def _infer_record_agent_key(history: Iterable[TimeStampedMessage]) -> Optional[str]:
    for ev in history:
        msg = ev.message
        for fld in ("recipient", "sender"):
            aid = getattr(msg, fld, None)
            if isinstance(aid, AgentId) and getattr(aid, "key", None):
                k = str(aid.key)
                if _RE_UUID.fullmatch(k):
                    return k
        if isinstance(msg, AGEPublishMessage) and isinstance(msg.topic_id, TopicId):
            if getattr(msg.topic_id, "source", None):
                k = str(msg.topic_id.source)
                if _RE_UUID.fullmatch(k):
                    return k
    return None


def _infer_runtime_agent_key(rt: Any) -> Optional[str]:
    for attr in ("_agent_factories", "_agent_instances"):
        d = getattr(rt, attr, None)
        if isinstance(d, dict):
            for k in d.keys():
                if isinstance(k, AgentId) and getattr(k, "key", None):
                    kk = str(k.key)
                    if _RE_UUID.fullmatch(kk):
                        return kk
    return None


def _collect_agent_ids(obj: Any, out: Set[AgentId]) -> None:
    if isinstance(obj, AgentId):
        out.add(obj)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _collect_agent_ids(k, out)
            _collect_agent_ids(v, out)
        return
    if isinstance(obj, (list, tuple, set)):
        for v in obj:
            _collect_agent_ids(v, out)
        return
    if hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            _collect_agent_ids(v, out)


def _remap_agent_id(aid: AgentId, old_key: str, new_key: str) -> AgentId:
    old_key = str(old_key)
    new_key = str(new_key)
    t = getattr(aid, "type", None)
    t_str = getattr(t, "type", None) if t is not None else None
    if aid.key != old_key and (not isinstance(t_str, str) or not t_str.endswith(old_key)):
        return aid
    base_type = _strip_suffix_uuid(t_str) if isinstance(t_str, str) else str(t)
    new_type_str = _replace_suffix_uuid(base_type, new_key)
    return AgentId(type=AgentType(new_type_str), key=new_key)


def _remap_topic_id(tid: TopicId, old_key: str, new_key: str) -> TopicId:
    old_key = str(old_key)
    new_key = str(new_key)
    t_str = str(getattr(tid, "type", ""))
    src_str = str(getattr(tid, "source", ""))
    if (src_str != old_key) and (not t_str.endswith(old_key)):
        return tid
    base_type = _strip_suffix_uuid(t_str)
    new_type_str = _replace_suffix_uuid(base_type, new_key)
    new_source = new_key if src_str == old_key else src_str
    return TopicId(type=new_type_str, source=new_source)


def _remap_any(obj: Any, old_key: str, new_key: str) -> Any:
    if isinstance(obj, AgentId):
        return _remap_agent_id(obj, old_key, new_key)
    if isinstance(obj, TopicId):
        return _remap_topic_id(obj, old_key, new_key)
    if isinstance(obj, dict):
        return {_remap_any(k, old_key, new_key): _remap_any(v, old_key, new_key) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_remap_any(v, old_key, new_key) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_remap_any(v, old_key, new_key) for v in obj)
    if isinstance(obj, set):
        return {_remap_any(v, old_key, new_key) for v in obj}
    if hasattr(obj, "__dict__") and not isinstance(obj, (str, bytes, int, float, bool)):
        try:
            new_obj = obj.__class__.__new__(obj.__class__)
            for k, v in obj.__dict__.items():
                setattr(new_obj, k, _remap_any(v, old_key, new_key))
            return new_obj
        except Exception:
            return obj
    return obj


def _find_event_by_timestamp(history: Iterable[TimeStampedMessage], cutoff: int) -> TimeStampedMessage | None:
    return next((m for m in history if m.timestamp == cutoff), None)


def _infer_groupchat_manager_agent(team: Any) -> AgentId | None:
    for obj in (team, getattr(team, "_team", None), getattr(team, "team", None)):
        if obj is None:
            continue
        topic_type = getattr(obj, "_group_chat_manager_topic_type", None)
        team_id = getattr(obj, "_team_id", None)
        if topic_type and team_id:
            return AgentId(type=topic_type, key=team_id)
    return None


@dataclass
class _Artifacts:
    history_path: Path
    checkpoints_path: Path


class DebuggerReplayer:
    def __init__(self, cfg: DebuggerConfig) -> None:
        self.cfg = cfg
        self._history: Optional[list[TimeStampedMessage]] = None
        self._checkpoints: Optional[Dict[int, Any]] = None
        self._fs_diffs: Optional[Dict[int, Any]] = None
        self._fs_root: Optional[Path] = None

    def _resolve_artifacts(self, record_dir: Path) -> _Artifacts:
        record_dir = Path(record_dir)
        paths = default_artifact_paths(record_dir)
        history = paths["history"]
        checkpoints = paths["checkpoints"]

        ckpt_json = record_dir / "checkpoints.json"
        if ckpt_json.exists():
            checkpoints = ckpt_json
        return _Artifacts(history_path=Path(history), checkpoints_path=Path(checkpoints))

    def _load_input_message(self) -> Any | None:
        if self.cfg.input_message_path is None:
            return None
        raw = Path(self.cfg.input_message_path).read_text(encoding="utf-8")
        msg = deserialize(raw)
        if msg is not None:
            return msg
        try:
            import json

            data = json.loads(raw)
            content = None
            if isinstance(data, dict):
                if isinstance(data.get("content"), str):
                    content = data["content"]
                elif isinstance(data.get("message", {}).get("content"), str):
                    content = data["message"]["content"]
                elif isinstance(data.get("response", {}).get("chat_message", {}).get("content"), str):
                    content = data["response"]["chat_message"]["content"]
            if isinstance(content, str):
                return content
        except Exception:
            pass
        raise ValueError(f"Failed to deserialize input message from {self.cfg.input_message_path}")

    def prepare(self) -> ReplaySpec:
        if self.cfg.record_dir is None:
            raise ValueError("record_dir is required for replay")
        if self.cfg.cutoff_timestamp is None:
            raise ValueError("cutoff_timestamp is required for replay")
        if self.cfg.input_message_path is not None and self.cfg.input_message_content is not None:
            raise ValueError("Only one of input_message_path or input_message_content is allowed")

        artifacts = self._resolve_artifacts(self.cfg.record_dir)
        history = load_pickle(artifacts.history_path)
        if not isinstance(history, list) or not history:
            raise ValueError(f"Invalid history at {artifacts.history_path}")

        cutoff = int(self.cfg.cutoff_timestamp)
        if cutoff < 0:
            event = history[-1]
            cutoff = int(event.timestamp)
        else:
            event = _find_event_by_timestamp(history, cutoff)
            if event is None and 0 <= cutoff < len(history):
                event = history[cutoff]
                cutoff = int(event.timestamp)
            if event is None:
                raise ValueError(f"cutoff_timestamp not found in history: {cutoff}")

        ckpt_path = artifacts.checkpoints_path
        if ckpt_path.suffix.lower() == ".json":
            idx = load_json(ckpt_path)
            if not isinstance(idx, dict):
                raise ValueError(f"Invalid checkpoints.json at {ckpt_path}")
            ckpts: Dict[int, Any] = {}
            for ts_str, p in idx.items():
                ts = int(ts_str)
                ckpts[ts] = load_pickle(Path(p))
        else:
            ckpts_loaded = load_pickle(ckpt_path)
            if not isinstance(ckpts_loaded, dict):
                raise ValueError(f"Invalid checkpoints at {ckpt_path} (expected dict[int, Any])")
            ckpts = ckpts_loaded

        self._history = history
        self._checkpoints = ckpts
        fs_path = artifacts.history_path.parent / "fs_diffs.pickle"
        if fs_path.exists():
            try:
                self._fs_diffs = load_pickle(fs_path)
            except Exception:
                self._fs_diffs = None

        record_agent_key = _infer_record_agent_key(history)
        input_message = self._load_input_message()
        input_content = self.cfg.input_message_content
        if isinstance(input_message, str):
            if input_content is not None:
                raise ValueError("input_message_content conflicts with content in input_message_path")
            input_content = input_message
            input_message = None
        return ReplaySpec(
            cutoff_timestamp=cutoff,
            event=event,
            record_agent_key=record_agent_key,
            input_message=input_message,
            input_content=input_content,
        )

    def set_fs_root(self, root: Path) -> None:
        self._fs_root = Path(root)

    async def _pause_runtime(self, rt: Any) -> None:
        was_running = getattr(rt, "is_running", None)
        if callable(was_running):
            self._runtime_was_running = bool(was_running())
        else:
            self._runtime_was_running = bool(getattr(rt, "_is_running", False))

        stop_processing = getattr(rt, "stop_processing", None)
        if callable(stop_processing):
            res = stop_processing()
            if inspect.isawaitable(res):
                await res
            return

        stop = getattr(rt, "stop", None)
        if callable(stop) and self._runtime_was_running:
            res = stop()
            if inspect.isawaitable(res):
                await res

    async def _resume_runtime(self, rt: Any) -> None:
        start_processing = getattr(rt, "start_processing", None)
        if callable(start_processing):
            res = start_processing()
            if inspect.isawaitable(res):
                await res
            return

        start = getattr(rt, "start", None)
        if callable(start):
            res = start()
            if inspect.isawaitable(res):
                await res

    async def apply(self, team: Any, spec: ReplaySpec) -> None:
        if self._history is None or self._checkpoints is None:
            raise RuntimeError("Call prepare() before apply().")
        if spec.cutoff_timestamp not in self._checkpoints:
            raise ValueError(f"No checkpoint for timestamp {spec.cutoff_timestamp}")

        rt = extract_runtime(team)
        if rt is None:
            raise RuntimeError("Failed to extract runtime from team.")

        checkpoint = self._checkpoints[spec.cutoff_timestamp]
        old_key = spec.record_agent_key
        if not old_key:
            agent_ids: Set[AgentId] = set()
            _collect_agent_ids(checkpoint, agent_ids)
            if agent_ids:
                old_key = str(next(iter(agent_ids)).key)

        new_key = _infer_runtime_agent_key(rt) or getattr(team, "_team_id", None)
        if not new_key or not old_key:
            raise RuntimeError(f"Cannot infer agent keys (old_key={old_key}, new_key={new_key})")

        await self._pause_runtime(rt)
        did_resume = False

        try:
            remapped_checkpoint = _remap_any(checkpoint, old_key, new_key)
            res = getattr(rt, "load_state")(remapped_checkpoint)
            if inspect.isawaitable(res):
                await res
            if self._fs_diffs is not None and self._fs_root is not None:
                restore_fs_state(self._fs_root, self._fs_diffs, spec.cutoff_timestamp)

            if spec.input_message is not None or spec.input_content is not None:
                input_message = None
                if spec.input_message is not None:
                    remapped = _remap_any(spec.input_message, old_key, new_key)
                    if hasattr(remapped, "content"):
                        input_message = remapped
                    elif hasattr(remapped, "message"):
                        input_message = getattr(remapped, "message", None)
                    else:
                        input_message = remapped
                elif spec.input_content is not None:
                    input_message = TextMessage(content=spec.input_content, source="user")
                if input_message is None:
                    raise ValueError("input_message_path/input_message_content produced no valid input message")

                recipient = _infer_groupchat_manager_agent(team)
                if recipient is None:
                    raise RuntimeError("Unable to infer group chat manager agent for input injection")

                await self._resume_runtime(rt)
                did_resume = True
                start_msg = GroupChatStart(messages=[input_message], output_task_messages=True)
                res = rt.send_message(start_msg, recipient)
                if inspect.isawaitable(res):
                    await res
                stop_when_idle = getattr(rt, "stop_when_idle", None)
                if callable(stop_when_idle):
                    res = stop_when_idle()
                    if inspect.isawaitable(res):
                        await res
                return

            ev = spec.event
            ev_msg = _remap_any(ev.message, old_key, new_key)

            if isinstance(ev_msg, AGESendMessage):
                res = rt.send_message(ev_msg.message, ev_msg.recipient, sender=ev_msg.sender)
                if inspect.isawaitable(res):
                    await res
            elif isinstance(ev_msg, AGEPublishMessage):
                res = rt.publish_message(ev_msg.message, ev_msg.topic_id)
                if inspect.isawaitable(res):
                    await res
            elif isinstance(ev_msg, AGEResponseMessage):
                raise ValueError("Replay only supports send/publish cutoff events; pick a different timestamp.")
            else:
                raise ValueError(f"Unsupported event message type: {type(ev_msg)}")

            await self._resume_runtime(rt)
            did_resume = True
            stop_when_idle = getattr(rt, "stop_when_idle", None)
            if callable(stop_when_idle):
                res = stop_when_idle()
                if inspect.isawaitable(res):
                    await res
        finally:
            if not did_resume:
                await self._resume_runtime(rt)
