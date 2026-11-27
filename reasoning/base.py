from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ReasoningContext:
    text: str
    short_term: list[dict[str, Any]] = field(default_factory=list)
    long_term: Any = None
    knowledge: Any = None
    conversation: Any = None
    task_id: str = ""


@dataclass(slots=True)
class Insight:
    module: str
    summary: str
    confidence: float
    evidence: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module, "summary": self.summary,
            "confidence": round(self.confidence, 4), "evidence": self.evidence,
            "metadata": self.metadata,
        }


@dataclass(slots=True)
class Thought:
    text: str
    insights: list[Insight] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def confidence(self) -> float:
        if not self.insights:
            return 0.0
        return sum(item.confidence for item in self.insights) / len(self.insights)

    @property
    def module_names(self) -> list[str]:
        return [item.module for item in self.insights]

    def by_module(self, name: str) -> Insight | None:
        return next((item for item in self.insights if item.module == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "modules": self.module_names, "confidence": round(self.confidence, 4),
            "insights": [item.to_dict() for item in self.insights],
            "warnings": self.warnings, "elapsed_ms": round(self.elapsed_ms, 3),
            "method": "parallel_deterministic_analysis",
        }


class ThoughtModule(ABC):
    name = "base"
    description = "思考分析模块"

    @abstractmethod
    def analyze(self, context: ReasoningContext) -> Insight:
        pass
