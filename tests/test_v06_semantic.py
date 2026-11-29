from __future__ import annotations

import json
import unittest

from agent.types import TaskStatus, ToolResult
from models.generative import GenerationResponse
from tools.base import BaseTool, ToolContext

from tests.helpers import AgentTestCase
from tests.test_v05_cognition import CreativeFakeModel


class SemanticFakeModel(CreativeFakeModel):
    architecture = "semantic_fake"

    def __init__(self) -> None:
        super().__init__()
        self.semantic_prompts = []
        self.invalid_semantic = False
        self.low_confidence = False

    def generate(self, request):
        if request.metadata.get("purpose") == "semantic_preprocessing":
            self.semantic_prompts.append(request.prompt)
            if self.invalid_semantic:
                return GenerationResponse("不是 JSON", self.architecture)
            text = request.prompt
            confidence = 0.4 if self.low_confidence else 0.95
            if "再算一次" in text:
                payload = {
                    "standalone_input": "计算 2+2", "primary_intent": "calculate",
                    "confidence": confidence, "tool_name": "calculator",
                    "arguments": {"expression": "2+2"}, "resolved_references": ["再算一次→计算 2+2"],
                }
            elif "把它记住" in text:
                payload = {
                    "standalone_input": "记住 计算结果：4", "primary_intent": "remember",
                    "confidence": confidence, "tool_name": "memory",
                    "arguments": {"action": "add", "content": "计算结果：4", "category": "user"},
                    "resolved_references": ["它→计算结果：4"],
                }
            elif "处理一下那个文件" in text:
                payload = {
                    "standalone_input": "处理一下那个文件", "primary_intent": "unknown",
                    "confidence": 0.3, "needs_clarification": True,
                    "clarification_question": "你指的是哪个文件，需要读取、搜索还是写入？",
                }
            elif "把五和六相加并记住" in text:
                payload = {
                    "standalone_input": "把五和六相加并记住", "primary_intent": "compound",
                    "confidence": confidence, "tool_name": None, "arguments": {},
                }
            elif "将六和七相加" in text:
                payload = {
                    "standalone_input": "计算 6+7", "primary_intent": "calculate",
                    "confidence": confidence, "tool_name": "calculator", "arguments": {"expression": "6+7"},
                }
            elif "歌词" in text:
                payload = {
                    "standalone_input": "写一首关于星空与希望的歌词", "primary_intent": "creative",
                    "confidence": confidence, "creative_kind": "lyrics",
                }
            else:
                payload = {
                    "standalone_input": (
                        "计算 2+2" if "计算 2+2" in text
                        else "计算 3+3" if "计算 3+3" in text else text
                    ),
                    "primary_intent": "unknown", "confidence": 0.1,
                }
            return GenerationResponse(json.dumps(payload, ensure_ascii=False), self.architecture)
        return super().generate(request)


class RecordingMediaTool(BaseTool):
    name = "video_generate"
    description = "测试用媒体文件记录器"

    def __init__(self, root):
        super().__init__()
        self.root = root
        self.arguments = []

    def execute(self, arguments, context):
        self.arguments.append(arguments)
        path = self.root / "workspace" / "verified.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test-artifact")
        return ToolResult.ok({"path": str(path), "formatted": "测试文件已写入"})


class SemanticPreprocessingTests(AgentTestCase):
    def activate(self) -> SemanticFakeModel:
        self.agent.models.register("semantic_fake", SemanticFakeModel)
        self.agent.switch_model("semantic_fake")
        self.agent.config.values["semantic_preprocessing_enabled"] = True
        return self.agent.model

    def test_natural_math_without_command_keyword(self) -> None:
        self.activate()
        result = self.agent.run("请帮我将六和七相加")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertEqual(result.steps[0].attempts[0].data["value"], 13)
        self.assertEqual(result.metadata["semantic_analysis"]["primary_intent"], "calculate")

    def test_previous_context_resolves_repeat_request(self) -> None:
        model = self.activate()
        self.assertEqual(self.agent.run("计算 2+2").status, TaskStatus.SUCCESS)
        result = self.agent.run("再算一次")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertIn("4", result.output)
        self.assertIn("计算结果：4", model.semantic_prompts[-1])
        self.assertTrue(result.metadata["semantic_analysis"]["resolved_references"])

    def test_pronoun_is_resolved_into_memory_content(self) -> None:
        self.activate()
        self.agent.run("计算 2+2")
        result = self.agent.run("把它记住")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        memories = self.agent.long_term.search("计算结果")
        self.assertEqual(memories[0]["content"], "计算结果：4")

    def test_ambiguous_request_asks_clarification_without_tool(self) -> None:
        self.activate()
        result = self.agent.run("处理一下那个文件")
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertIn("哪个文件", result.output)
        self.assertEqual(result.steps[0].attempts, [])
        self.assertTrue(result.metadata["semantic_analysis"]["needs_clarification"])

    def test_low_confidence_memory_write_is_blocked(self) -> None:
        model = self.activate()
        model.low_confidence = True
        result = self.agent.run("把它记住")
        self.assertIn("把握不足", result.output)
        self.assertEqual(self.agent.long_term.search(), [])

    def test_invalid_semantic_json_falls_back_to_safe_rule(self) -> None:
        model = self.activate()
        model.invalid_semantic = True
        result = self.agent.run("计算 3+3")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertIn("6", result.output)
        self.assertFalse(result.metadata["semantic_analysis"]["applied"])

    def test_media_fallback_requires_real_tool_and_file(self) -> None:
        model = self.activate()
        model.invalid_semantic = True
        tool = RecordingMediaTool(self.root)
        self.agent.tools.register(tool, replace=True)
        result = self.agent.run("生成一个2秒的原生短剧视频：两只拟人小鸡打篮球，旁白只有“加油”。")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertFalse(result.metadata["semantic_analysis"]["applied"])
        self.assertEqual(result.steps[0].tool_name, "video_generate")
        self.assertEqual(tool.arguments[0]["narration"], "加油")
        self.assertEqual(tool.arguments[0]["seconds_per_scene"], 1.0)
        self.assertTrue(result.metadata["media_verification"]["verified"])
        self.assertNotIn("ensemble", result.metadata)

    def test_text_only_claim_cannot_complete_media_task(self) -> None:
        model = self.activate()
        model.invalid_semantic = True
        self.agent.tools.unregister("video_generate")
        result = self.agent.run("生成一个2秒的原生短剧视频")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertFalse(result.metadata["media_verification"]["verified"])
        self.assertIn("不能替代真实工具和文件", result.output)

    def test_semantic_json_repair_preserves_media_parameters(self) -> None:
        class RepairModel(SemanticFakeModel):
            def generate(self, request):
                if request.metadata.get("purpose") == "semantic_preprocessing":
                    self.semantic_prompts.append(request.prompt)
                    if len(self.semantic_prompts) == 1:
                        return GenerationResponse('{"standalone_input": "broken', self.architecture)
                    return GenerationResponse(json.dumps({
                        "standalone_input": "生成一个2秒的原生短剧视频",
                        "primary_intent": "video_generate", "confidence": 0.97,
                        "tool_name": "video_generate",
                        "arguments": {"prompt": "生成一个2秒的原生短剧视频", "duration": 2, "narration": "加油"},
                    }, ensure_ascii=False), self.architecture)
                return super().generate(request)
        self.agent.models.register("repair_model", RepairModel)
        self.agent.switch_model("repair_model")
        self.agent.config.values["semantic_preprocessing_enabled"] = True
        self.agent.tools.register(RecordingMediaTool(self.root), replace=True)
        result = self.agent.run("生成一个2秒的原生短剧视频")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertTrue(result.metadata["semantic_analysis"]["applied"])
        self.assertEqual(len(self.agent.model.semantic_prompts), 2)
        self.assertTrue(result.metadata["media_verification"]["verified"])

    def test_media_fallback_does_not_capture_explanations_or_negation(self) -> None:
        from decision.semantic_policy import SemanticPolicy
        self.assertIsNone(SemanticPolicy.explicit_media_tool("解释视频生成的原理"))
        self.assertIsNone(SemanticPolicy.explicit_media_tool("不要生成视频"))
        self.assertIsNone(SemanticPolicy.explicit_media_tool("How to generate a video"))
        self.assertEqual(SemanticPolicy.explicit_media_tool("生成一个2秒的原生短剧视频"), "video_generate")
        self.assertEqual(SemanticPolicy.explicit_media_tool("generate a short video"), "video_generate")
        self.assertIsNone(SemanticPolicy.explicit_media_tool("generate a video and a picture"))

    def test_compound_media_input_keeps_multi_step_planning(self) -> None:
        from perception.semantic import SemanticAnalysis
        analysis = SemanticAnalysis("生成视频然后记住成果路径", primary_intent="compound", confidence=0.95)
        self.assertIsNone(self.agent._media_action_prediction(analysis.standalone_input, analysis))

    def test_semantic_creative_intent_reaches_creative_core(self) -> None:
        self.activate()
        result = self.agent.run("请创作一首关于星空与希望的歌词")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertEqual(result.metadata["creative"]["kind"], "lyrics")
        self.assertIn("副歌", result.output)


if __name__ == "__main__":
    unittest.main()
