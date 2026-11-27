from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from decision.decision import Decision, DecisionMaker
from models.base import ModelResponse


@dataclass(slots=True)
class PlanStep:
    step_id: str
    decision: Decision
    depends_on: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TaskPlan:
    steps: list[PlanStep]
    metadata: dict[str, Any] = field(default_factory=dict)


class Planner:
    def __init__(self, decision_maker: DecisionMaker | None = None) -> None:
        self.decision_maker = decision_maker or DecisionMaker()

    def build(self, predictions: list[ModelResponse]) -> TaskPlan:
        steps: list[PlanStep] = []
        previous_id: str | None = None
        for index, prediction in enumerate(predictions, 1):
            decision = self.decision_maker.decide(prediction)
            if decision.kind == "response" and not decision.supported and steps:
                decision.response = f"步骤 {index} 未规划：{decision.response}"
            step_id = f"step_{index}"
            dependencies = [previous_id] if previous_id and decision.kind == "tool" else []
            steps.append(PlanStep(step_id, decision, dependencies))
            previous_id = step_id
        return TaskPlan(steps=steps, metadata={"planner": "sequential_rule_planner"})
