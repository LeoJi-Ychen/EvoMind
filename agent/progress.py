from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ProgressEvent:
    kind: str
    message: str
    elapsed_seconds: float
    step_id: str | None = None
    status: str | None = None
    tool_name: str | None = None
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "message": self.message,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "step_id": self.step_id, "status": self.status,
            "tool_name": self.tool_name, "detail": self.detail,
        }
