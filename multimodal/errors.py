from __future__ import annotations

from typing import Any


class MediaGenerationError(ValueError):
    def __init__(self, code: str, message: str, stage: str, **details: Any) -> None:
        super().__init__(f"{stage}：{message}")
        self.code = code
        self.stage = stage
        self.details = details
