from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from decision.decision import Decision
from decision.semantic_policy import SemanticPolicy
from models.generative import BaseGenerativeModel, GenerationRequest
from models.router import extract_json_object
from perception.semantic import SemanticAnalysis
from planning.planner import PlanStep, TaskPlan
from reasoning.base import Thought


@dataclass(slots=True)
class ModelPlanResult:
    mode: str
    task_plan: TaskPlan | None = None
    creative_kind: str | None = None
    confidence: float = 0.0
    reason: str = ""
    applied: bool = True
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "creative_kind": self.creative_kind,
            "confidence": self.confidence, "reason": self.reason, "applied": self.applied,
            "warnings": self.warnings, "method": "local_llm_validated_task_planning",
            "steps": [
                {
                    "step_id": step.step_id, "tool_name": step.decision.tool_name,
                    "arguments": step.decision.arguments, "depends_on": step.depends_on,
                    "response": step.decision.response,
                }
                for step in self.task_plan.steps
            ] if self.task_plan else [],
        }


class ModelFirstPlanner:
    def __init__(
        self,
        model: BaseGenerativeModel,
        rules: dict[str, Any],
        max_steps: int = 6,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.rules = rules
        self.max_steps = max_steps
        self.seed = seed
        self.argument_policy = SemanticPolicy(rules)

    def plan(
        self,
        text: str,
        analysis: SemanticAnalysis,
        thought: Thought,
        available_tools: list[str],
        task_id: str,
    ) -> ModelPlanResult:
        try:
            response = self.model.generate(GenerationRequest(
                prompt=self._prompt(text, analysis, thought, available_tools),
                system_prompt=(
                    "你是奇点内置的任务规划器。你只生成计划，不执行操作。优先使用本地工具获得可验证结果，"
                    "普通对话交给 cognitive，歌词文章交给 creative。只输出一个 JSON 对象。"
                ),
                max_tokens=700, temperature=0.05, seed=self.seed,
                metadata={"task_id": task_id, "purpose": "model_first_planning"},
            ))
            return self._parse(text, analysis, response.text, available_tools)
        except Exception as exc:
            return ModelPlanResult(
                "fallback", applied=False,
                warnings=[f"模型规划失败，回退确定性规划：{type(exc).__name__}: {exc}"],
            )

    def _prompt(
        self, text: str, analysis: SemanticAnalysis, thought: Thought, tools: list[str]
    ) -> str:
        evidence = []
        for name in ("memory_association", "knowledge_association"):
            insight = thought.by_module(name)
            if insight:
                evidence.extend([
                    {"type": name, "content": str(item.get("content", ""))[:600], "source": item.get("source")}
                    for item in insight.evidence[:2]
                ])
        schema = {
            "mode": "execute/cognitive/creative",
            "confidence": 0.0,
            "reason": "简短规划依据",
            "creative_kind": "lyrics/article/null",
            "steps": [
                {
                    "step_id": "step_1", "action": "tool/response", "tool_name": "calculator",
                    "arguments": {"expression": "8+9"}, "depends_on": [],
                    "response": "仅 response 步骤使用的文本",
                }
            ],
        }
        examples = self.rules.get("planning_examples", [
            {
                "user": "请把八和九相加，然后记住结果",
                "output": {
                    "mode": "execute", "confidence": 0.97,
                    "steps": [
                        {"step_id": "step_1", "action": "tool", "tool_name": "calculator", "arguments": {"expression": "8+9"}, "depends_on": []},
                        {"step_id": "step_2", "action": "tool", "tool_name": "memory", "arguments": {"action": "add", "content": "{{previous}}", "category": "user"}, "depends_on": ["step_1"]},
                    ],
                },
            }
        ])
        return (
            f"【规划管理规则】\n{json.dumps(self.rules.get('planning_policy', self.rules.get('policy', [])), ensure_ascii=False)}\n\n"
            f"【规划示例】\n{json.dumps(examples, ensure_ascii=False)}\n\n"
            f"【语义分析】\n{json.dumps(analysis.to_dict(), ensure_ascii=False)}\n\n"
            f"【可用工具】\n{', '.join(tools)}\n\n"
            f"【本地依据】\n{json.dumps(evidence, ensure_ascii=False)}\n\n"
            f"【最新用户输入】\n{text}\n\n【输出 schema】\n{json.dumps(schema, ensure_ascii=False)}"
        )

    def _parse(
        self, original: str, analysis: SemanticAnalysis, text: str, available_tools: list[str]
    ) -> ModelPlanResult:
        try:
            payload = extract_json_object(text)
            mode = str(payload.get("mode", ""))
            if mode not in {"execute", "cognitive", "creative"}:
                raise ValueError("无效规划模式")
            confidence = max(0.0, min(float(payload.get("confidence", 0.0)), 1.0))
            if confidence < float(self.rules.get("confidence_threshold", 0.6)):
                raise ValueError("规划置信度不足")
            if mode == "cognitive":
                return ModelPlanResult(mode, confidence=confidence, reason=str(payload.get("reason", "")))
            if mode == "creative":
                kind = payload.get("creative_kind") or analysis.creative_kind or "article"
                if kind not in {"lyrics", "article"}:
                    raise ValueError("无效创作类型")
                return ModelPlanResult(mode, creative_kind=kind, confidence=confidence, reason=str(payload.get("reason", "")))
            steps = payload.get("steps", [])
            if not isinstance(steps, list) or not 1 <= len(steps) <= self.max_steps:
                raise ValueError("计划步骤为空或超过上限")
            plan_steps: list[PlanStep] = []
            seen: set[str] = set()
            tools_used: list[str] = []
            for index, raw in enumerate(steps, 1):
                if not isinstance(raw, dict):
                    raise ValueError("计划步骤必须是对象")
                step_id = str(raw.get("step_id", f"step_{index}"))
                if not re_safe_id(step_id) or step_id in seen:
                    raise ValueError("步骤 ID 无效或重复")
                dependencies = raw.get("depends_on", [])
                if not isinstance(dependencies, list) or any(dependency not in seen for dependency in dependencies):
                    raise ValueError("依赖必须指向已完成的前置步骤")
                action = str(raw.get("action", "tool"))
                if action == "tool":
                    tool = str(raw.get("tool_name", ""))
                    if tool not in available_tools:
                        raise ValueError(f"计划使用不可用工具：{tool}")
                    arguments = raw.get("arguments", {})
                    if not isinstance(arguments, dict):
                        raise ValueError("工具参数必须是对象")
                    normalized = self.argument_policy._normalize_arguments(
                        tool, analysis.primary_intent, dict(arguments)
                    )
                    if normalized is None:
                        raise ValueError(f"工具 {tool} 缺少必需参数")
                    decision = Decision(kind="tool", tool_name=tool, arguments=normalized)
                    tools_used.append(tool)
                elif action == "response":
                    decision = Decision(kind="response", response=str(raw.get("response", "")), supported=True)
                else:
                    raise ValueError("无效步骤行为")
                seen.add(step_id)
                plan_steps.append(PlanStep(step_id, decision, dependencies))
            required_tool = self.argument_policy.INTENT_TOOLS.get(analysis.primary_intent)
            if required_tool and required_tool not in tools_used:
                raise ValueError(f"语义意图要求使用 {required_tool}，模型计划未满足")
            if not tools_used and analysis.primary_intent in {"dialogue", "unknown"}:
                return ModelPlanResult("cognitive", confidence=confidence, reason="无工具任务转为多脑对话")
            return ModelPlanResult(
                "execute", TaskPlan(plan_steps, {"planner": "local_llm_validated"}),
                confidence=confidence, reason=str(payload.get("reason", "")),
            )
        except Exception as exc:
            return ModelPlanResult(
                "fallback", applied=False,
                warnings=[f"模型计划校验失败，回退确定性规划：{type(exc).__name__}: {exc}"],
            )


def re_safe_id(value: str) -> bool:
    return bool(value) and len(value) <= 40 and all(character.isalnum() or character in {"_", "-"} for character in value)
