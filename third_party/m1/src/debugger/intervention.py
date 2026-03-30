from __future__ import annotations

import threading
from typing import Any, Awaitable, Callable, List

from autogen_core import AgentId, DropMessage, InterventionHandler, MessageContext

from .types import (
    AGEPublishMessage,
    AGEResponseMessage,
    AGESendMessage,
    TimeStampedMessage,
)


class Counter:
    def __init__(self) -> None:
        self._count: int = 0
        self._lock = threading.Lock()

    def increment(self) -> None:
        with self._lock:
            self._count += 1

    def get(self) -> int:
        with self._lock:
            return self._count

    def set(self, value: int) -> None:
        with self._lock:
            self._count = value


class DebuggerInterventionHandler(InterventionHandler):
    """Records message events and checkpoints runtime state.

    This mirrors microsoft/agdebugger's AgDebuggerInterventionHandler.

    Timestamp semantics:
      - Before adding message event at timestamp t, we call checkpoint_func(t).
      - Then we append the event (with timestamp t) to history.
      - Then t++.

    That makes checkpoint[t] correspond to *state before processing event t*.
    """

    def __init__(
        self,
        checkpoint_func: Callable[[int], Awaitable[None]],
        history: List[TimeStampedMessage] | None = None,
    ) -> None:
        self.drop = False
        self.history: List[TimeStampedMessage] = [] if history is None else history
        self.timestamp_counter = Counter()
        self.checkpoint_func = checkpoint_func

        if len(self.history) > 0:
            self.timestamp_counter.set(self.history[-1].timestamp + 1)

    @property
    def drop_next(self) -> bool:
        return self.drop

    @drop_next.setter
    def drop_next(self, value: bool) -> None:
        self.drop = value

    def _add(self, msg: AGEPublishMessage | AGESendMessage | AGEResponseMessage) -> None:
        t = self.timestamp_counter.get()
        self.history.append(TimeStampedMessage(message=msg, timestamp=t))
        self.timestamp_counter.increment()

    async def on_send(
        self, message: Any, *, message_context: MessageContext, recipient: AgentId
    ) -> Any | type[DropMessage]:
        if self.drop:
            self.drop = False
            return DropMessage

        t = self.timestamp_counter.get()
        await self.checkpoint_func(t)

        m = AGESendMessage(
            message=message,
            sender=message_context.sender,
            recipient=recipient,
            message_id=getattr(message_context, "message_id", None),
        )
        self._add(m)
        return message

    async def on_publish(self, message: Any, *, message_context: MessageContext) -> Any | type[DropMessage]:
        if self.drop:
            self.drop = False
            return DropMessage

        t = self.timestamp_counter.get()
        await self.checkpoint_func(t)

        m = AGEPublishMessage(
            message=message,
            sender=message_context.sender,
            topic_id=message_context.topic_id,  # type: ignore
            message_id=getattr(message_context, "message_id", None),
        )
        self._add(m)
        return message

    async def on_response(self, message: Any, *, sender: AgentId, recipient: AgentId | None) -> Any | type[DropMessage]:
        if self.drop:
            self.drop = False
            return DropMessage

        t = self.timestamp_counter.get()
        await self.checkpoint_func(t)

        m = AGEResponseMessage(message=message, sender=sender, recipient=recipient)
        self._add(m)
        return message

    def get_message_at_timestamp(self, timestamp: int) -> TimeStampedMessage | None:
        return next((m for m in self.history if m.timestamp == timestamp), None)

    def purge_history_after_cutoff(self, cutoff: int) -> None:
        self.history = [m for m in self.history if m.timestamp < cutoff]
