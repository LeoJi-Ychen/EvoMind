from __future__ import annotations

import json
import unittest

from agent.types import TaskStatus
from models.generative import GenerationResponse

from tests.helpers import AgentTestCase
from tests.test_v06_semantic import SemanticFakeModel


class DominantFakeModel(SemanticFakeModel):
    architecture = "dominant_fake"

    def __init__(self) -> None:
        super().__init__()
        self.invalid_plan = False
        self.purposes = []

    def generate(self, request):
        purpose = request.metadata.get("purpose")
        self.purposes.append(purpose)
        if purpose == "model_first_planning":
            if self.invalid_plan:
                return GenerationResponse("无效计划", self.architecture)
            if "将六和七相加" in request.prompt:
                payload = {
                    "mode": "execute", "confidence": 0.9,
                    "steps": [{"step_id": "step_1", "action": "response", "response": "绕过工具"}],
                }
            else:
                payload = {
                    "mode": "execute", "confidence": 0.97, "reason": "先计算再记忆",
                    "steps": [
                        {"step_id": "step_1", "action": "tool", "tool_name": "calculator", "arguments": {"expression": "5+6"}, "depends_on": []},
                        {"step_id": "step_2", "action": "tool", "tool_name": "memory", "arguments": {"action": "add", "content": "{{previous}}", "category": "user"}, "depends_on": ["step_1"]},
                    ],
                }
            return GenerationResponse(json.dumps(payload, ensure_ascii=False), self.architecture)
        if purpose == "model_result_evaluation":
            return GenerationResponse(json.dumps({
                "verdict": "success", "confidence": 0.96,
                "summary": "模型复核：计算结果为11，且已保存到记忆。", "issues": [],
            }, ensure_ascii=False), self.architecture)
        if purpose == "model_conversation_summary":
            return GenerationResponse("模型压缩摘要：用户连续完成了计算和记忆任务。", self.architecture)
        return super().generate(request)


class ModelDominantPipelineTests(AgentTestCase):
    def activate(self) -> DominantFakeModel:
        self.agent.models.register("dominant_fake", DominantFakeModel)
        self.agent.switch_model("dominant_fake")
        self.agent.config.values.update(
            semantic_preprocessing_enabled=True,
            model_planning_enabled=True,
            model_evaluation_enabled=True,
            model_evaluation_mode="always",
            model_memory_summary_enabled=True,
        )
        return self.agent.model

    def test_model_plans_multistep_and_model_synthesizes_results(self) -> None:
        self.activate()
        result = self.agent.run("把五和六相加并记住")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertEqual([step.tool_name for step in result.steps], ["calculator", "memory"])
        self.assertEqual(result.steps[0].attempts[0].data["value"], 11)
        self.assertIn("计算结果：11", result.steps[1].attempts[0].data["item"]["content"])
        self.assertEqual(result.output, "模型复核：计算结果为11，且已保存到记忆。")
        self.assertEqual(result.metadata["model_plan"]["mode"], "execute")
        self.assertEqual(result.metadata["model_evaluation"]["verdict"], "success")

    def test_invalid_model_plan_falls_back_to_semantic_and_rules(self) -> None:
        model = self.activate()
        model.invalid_plan = True
        result = self.agent.run("计算 3+3")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertFalse(result.metadata["model_plan"]["applied"])
        self.assertEqual(result.steps[0].attempts[0].data["value"], 6)

    def test_plan_cannot_bypass_required_calculator(self) -> None:
        self.activate()
        result = self.agent.run("请帮我将六和七相加")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertFalse(result.metadata["model_plan"]["applied"])
        self.assertEqual(result.steps[0].tool_name, "calculator")
        self.assertEqual(result.steps[0].attempts[0].data["value"], 13)

    def test_learning_trace_contains_plan_and_evaluation(self) -> None:
        self.activate()
        result = self.agent.run("把五和六相加并记住")
        self.agent.feedback(result.task_id, 5, "规划和结果都正确")
        self.agent.confirmation_handler = lambda message: True
        count, path = self.agent.export_samples("planning_traces.jsonl")
        self.assertEqual(count, 1)
        record = json.loads(path.read_text(encoding="utf-8").strip())
        self.assertEqual(record["model_plan"]["mode"], "execute")
        self.assertEqual(record["model_evaluation"]["verdict"], "success")
        self.assertIn("semantic_analysis", record)

    def test_model_summary_replaces_extractive_summary_but_keeps_raw_events(self) -> None:
        self.activate()
        self.agent.conversation.compress_threshold = 4
        self.agent.conversation.keep_recent = 2
        self.agent.run("把五和六相加并记住")
        self.agent.run("把五和六相加并记住")
        summary = self.agent.conversation.summaries()[0]
        self.assertIn("模型压缩摘要", summary["content"])
        self.assertEqual(self.agent.conversation.stats()["events"], 4)
        self.assertTrue(self.agent.conversation.search("把五和六相加并记住"))


if __name__ == "__main__":
    unittest.main()
