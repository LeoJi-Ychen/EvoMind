from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol


class SupervisedLearner(ABC):
    @abstractmethod
    def fit(self, samples: list[dict[str, Any]]) -> Any:
        pass

    @abstractmethod
    def evaluate(self, samples: list[dict[str, Any]]) -> dict[str, float]:
        pass


class RewardFunction(Protocol):
    def __call__(self, task: dict[str, Any], feedback: dict[str, Any]) -> float: ...


class ExperienceReplay(ABC):
    @abstractmethod
    def add(self, experience: dict[str, Any]) -> None:
        pass

    @abstractmethod
    def sample(self, size: int) -> list[dict[str, Any]]:
        pass


class ModelPromotionPolicy(ABC):
    @abstractmethod
    def approve(self, candidate_metrics: dict[str, float], baseline_metrics: dict[str, float]) -> bool:
        pass
