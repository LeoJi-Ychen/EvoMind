from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUSPENDED = "suspended"
    SKIPPED = "skipped"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"


@dataclass(slots=True)
class ToolResult:
    success: bool
    data: Any = None
    error: str | None = None
    code: str = "OK"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def ok(cls, data: Any = None, **metadata: Any) -> ToolResult:
        return cls(success=True, data=data, metadata=metadata)

    @classmethod
    def fail(cls, error: str, code: str = "TOOL_ERROR", **metadata: Any) -> ToolResult:
        return cls(success=False, error=error, code=code, metadata=metadata)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class StepRecord:
    step_id: str
    tool_name: str | None
    arguments: dict[str, Any]
    status: TaskStatus = TaskStatus.PENDING
    attempts: list[ToolResult] = field(default_factory=list)
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    duration_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "status": self.status.value,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "duration_seconds": self.duration_seconds,
        }


@dataclass(slots=True)
class TaskResult:
    task_id: str
    user_input: str
    status: TaskStatus
    output: str
    steps: list[StepRecord] = field(default_factory=list)
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    duration_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "user_input": self.user_input,
            "status": self.status.value,
            "output": self.output,
            "steps": [step.to_dict() for step in self.steps],
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "duration_seconds": self.duration_seconds,
            "metadata": self.metadata,
        }
