from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from autogen_core import AgentId, TopicId


@dataclass
class AGESendMessage:
    message: Any
    sender: AgentId | None
    recipient: AgentId
    message_id: str | None = None


@dataclass
class AGEPublishMessage:
    message: Any
    sender: AgentId | None
    topic_id: TopicId
    message_id: str | None = None


@dataclass
class AGEResponseMessage:
    message: Any
    sender: AgentId | None
    recipient: AgentId | None


@dataclass
class TimeStampedMessage:
    message: AGEPublishMessage | AGESendMessage | AGEResponseMessage
    timestamp: int


@dataclass
class ReplaySpec:
    # the timestamp of the cutoff (AGDebugger semantics)
    cutoff_timestamp: int

    # the original message event at cutoff
    event: TimeStampedMessage

    # The "agent key" (typically a UUID-like string) used in the recorded run.
    # In AutoGen group chats this often appears as AgentId.key and TopicId.source.
    # We use it to remap recorded AgentIds/TopicIds onto the newly created team/runtime.
    record_agent_key: Optional[str] = None

    # Optional intervention: inject a new input message after loading the cutoff checkpoint.
    input_message: Any | None = None
    input_content: str | None = None



@dataclass
class PersistedRun:
    meta: Dict[str, Any]
    history: List[TimeStampedMessage]
    checkpoints: Dict[int, Any]
