from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any

from models.base import BaseModel


@dataclass(slots=True)
class GenerationRequest:
    prompt: str
    system_prompt: str = ""
    max_tokens: int = 512
    temperature: float = 0.4
    top_p: float = 0.9
    seed: int = 0
    stop: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GenerationResponse:
    text: str
    model: str
    finish_reason: str = "unknown"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseGenerativeModel(BaseModel):
    supports_generation = True
    supports_streaming = False

    def __init__(self) -> None:
        super().__init__()
        self._generation_observer: Any = None

    def set_generation_observer(self, observer: Any = None) -> None:
        self._generation_observer = observer

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResponse:
        pass
