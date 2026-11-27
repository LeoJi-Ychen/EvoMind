from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from agent.types import TaskResult
from agent.utils import local_timestamp


@dataclass(slots=True)
class MemoryEvent:
    role: str
    content: str
    timestamp: str
    metadata: dict[str, Any]


class ShortTermMemory:
    def __init__(self, capacity: int = 30) -> None:
        self._events: deque[MemoryEvent] = deque(maxlen=capacity)

    def add(self, role: str, content: str, **metadata: Any) -> None:
        self._events.append(MemoryEvent(role, content, local_timestamp(), metadata))

    def add_task(self, result: TaskResult) -> None:
        self.add("task", result.output, task_id=result.task_id, status=result.status.value)

    def context(self, limit: int | None = None) -> list[dict[str, Any]]:
        events = list(self._events)
        if limit is not None:
            events = events[-limit:]
        return [
            {"role": event.role, "content": event.content, "timestamp": event.timestamp, **event.metadata}
            for event in events
        ]

    def clear(self) -> None:
        self._events.clear()

    def __len__(self) -> int:
        return len(self._events)
