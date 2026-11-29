from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable


class ModelState(str, Enum):
    UNINITIALIZED = "uninitialized"
    READY = "ready"
    LOADED = "loaded"
    UNLOADED = "unloaded"
    ERROR = "error"


@dataclass(slots=True)
class ModelRequest:
    text: str
    intent_hint: str = "unknown"
    parameters: dict[str, Any] = field(default_factory=dict)
    context: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class ModelResponse:
    intent: str
    confidence: float
    parameters: dict[str, Any] = field(default_factory=dict)
    source_text: str = ""
    reasoning: str = "规则匹配"
    unsupported_reason: str | None = None


class BaseModel(ABC):
    architecture = "base"
    description = "本地模型接口"
    is_trained_language_model = False

    def __init__(self) -> None:
        self._state = ModelState.UNINITIALIZED
        self._checkpoint: Path | None = None

    @abstractmethod
    def predict(self, request: ModelRequest) -> ModelResponse:
        pass

    def initialize(self) -> None:
        self._state = ModelState.READY

    def load(self, checkpoint: str | Path | None = None) -> None:
        if checkpoint is not None:
            path = Path(checkpoint)
            if not path.is_file():
                raise FileNotFoundError(f"模型检查点不存在：{path}")
            self._checkpoint = path.resolve()
        self._state = ModelState.LOADED

    def unload(self) -> None:
        self._checkpoint = None
        self._state = ModelState.UNLOADED

    def status(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "state": self._state.value,
            "checkpoint": str(self._checkpoint) if self._checkpoint else None,
            "is_trained_language_model": self.is_trained_language_model,
        }

    def save(self, destination: str | Path) -> Path:
        raise NotImplementedError("该模型不支持保存训练权重")

    def train(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        raise NotImplementedError("该模型不支持训练；规则更新不等于神经网络训练")


ModelFactory = Callable[[], BaseModel]


class ModelRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, ModelFactory] = {}

    def register(self, name: str, factory: ModelFactory, replace: bool = False) -> None:
        key = name.strip().casefold()
        if not key:
            raise ValueError("模型名称不能为空")
        if key in self._factories and not replace:
            raise ValueError(f"模型已注册：{key}")
        self._factories[key] = factory

    def create(self, name: str, load: bool = True) -> BaseModel:
        key = name.strip().casefold()
        if key not in self._factories:
            raise KeyError(f"未注册的模型：{name}")
        model = self._factories[key]()
        model.initialize()
        if load:
            model.load()
        return model

    def names(self) -> list[str]:
        return sorted(self._factories)
