from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent.core import LocalAgent
from agent.types import TaskStatus
from learning.evolution import CodeEvolutionEngine
from models.base import ModelRequest, ModelResponse, ModelState
from models.generative import BaseGenerativeModel, GenerationRequest, GenerationResponse
from models.local_gguf import GGUFSettings, LocalGGUFModel
from models.local_transformers import HFSettings, LocalTransformersModel
from reasoning.base import Thought
from reasoning.ensemble import BrainEnsemble

from tests.helpers import AgentTestCase


class FakeLocalLanguageModel(BaseGenerativeModel):
    architecture = "fake_local_language_model"
    is_trained_language_model = True

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[GenerationRequest] = []
        self.parallel_barrier: threading.Barrier | None = None
        self.parallel_state: dict[str, int] = {"active": 0, "maximum": 0}
        self.parallel_lock = threading.Lock()

    def predict(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse("unknown", 0.0, source_text=request.text, reasoning="交给多脑")

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if request.metadata.get("brain") and self.parallel_barrier:
            with self.parallel_lock:
                self.parallel_state["active"] += 1
                self.parallel_state["maximum"] = max(self.parallel_state["maximum"], self.parallel_state["active"])
            self.parallel_barrier.wait(timeout=2)
            with self.parallel_lock:
                self.parallel_state["active"] -= 1
        system = request.system_prompt
        if "独立评审器" in system:
            text = json.dumps({"scores": [
                {"brain": "逻辑脑", "score": 0.95},
                {"brain": "批判脑", "score": 0.6},
                {"brain": "关联脑", "score": 0.5},
            ]}, ensure_ascii=False)
        elif "融合脑" in system:
            text = "本地依据是验证结论的基础；证据不足时必须说明无法确认，并保留来源和检查步骤。"
        elif "逻辑脑" in system:
            text = "本地依据是验证结论的基础，应保留检查步骤和来源。"
        elif "批判脑" in system:
            text = "证据不足时必须说明无法确认，不能编造来源。"
        elif "关联脑" in system:
            text = "可以结合已有记忆与知识，但要区分记录和事实。"
        elif "代码提案器" in system:
            text = "```python\nclass ReadOnlyProposal:\n    pass\n```"
        else:
            text = "这是本地模型回答。"
        return GenerationResponse(text, self.architecture, "stop", 10, 8, {"local_only": True})


class MultiBrainTests(AgentTestCase):
    def activate_fake_model(self) -> FakeLocalLanguageModel:
        self.agent.models.register("fake_llm", FakeLocalLanguageModel)
        self.agent.switch_model("fake_llm")
        return self.agent.model

    def test_agent_name_and_local_model_registration(self) -> None:
        self.assertEqual(self.agent.config.values["agent_name"], "EvoMind")
        self.assertIn("local_gguf", self.agent.models.names())
        self.assertIn("local_transformers", self.agent.models.names())
        self.assertFalse(self.agent.status()["multi_brain_enabled"])

    def test_three_brains_critic_selection_and_complementary_fusion(self) -> None:
        model = self.activate_fake_model()
        result = self.agent.run("本地依据和证据如何支持结论？")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        ensemble = result.metadata["ensemble"]
        self.assertEqual(len(ensemble["candidates"]), 3)
        self.assertEqual(ensemble["selected_brain"], "逻辑脑")
        self.assertTrue(ensemble["fusion_applied"])
        self.assertIn("无法确认", result.output)
        selected = next(item for item in ensemble["candidates"] if item["brain"] == "逻辑脑")
        self.assertEqual(selected["score"], max(item["score"] for item in ensemble["candidates"]))
        self.assertEqual(len({item["text"] for item in ensemble["candidates"]}), 3)
        self.assertGreaterEqual(len(model.requests), 5)
        candidate_seeds = [item.seed for item in model.requests if item.metadata.get("brain")]
        self.assertEqual(len(candidate_seeds), len(set(candidate_seeds)))

    def test_independent_generation_actually_uses_parallel_workers(self) -> None:
        model = FakeLocalLanguageModel()
        model.initialize()
        model.load()
        model.parallel_barrier = threading.Barrier(3)
        ensemble = BrainEnsemble(model, self.agent.brain_policy, max_workers=3, critic_enabled=False)
        try:
            result = ensemble.respond("本地依据和证据如何支持结论？", Thought("测试"), "abcdef123456")
        finally:
            ensemble.close()
        self.assertEqual(model.parallel_state["maximum"], 3)
        self.assertEqual(len(result.candidates), 3)

    def test_feedback_optimizes_selection_policy_and_persists(self) -> None:
        self.activate_fake_model()
        result = self.agent.run("本地依据和证据如何支持结论？")
        saved = self.agent.feedback(result.task_id, 5, "选择合理")
        self.assertEqual(saved["brain_policy"]["brain"], "逻辑脑")
        self.assertAlmostEqual(saved["brain_policy"]["new_weight"], 1.1)
        self.assertIn("不是神经网络权重", saved["brain_policy"]["scope"])
        self.config.values["model_type"] = "rule_based"
        self.restart()
        self.assertAlmostEqual(self.agent.brain_policy.weight("逻辑脑"), 1.1)

    def test_negative_feedback_creates_unexecuted_code_proposal(self) -> None:
        self.activate_fake_model()
        core_path = Path(__file__).resolve().parents[1] / "agent" / "core.py"
        before = core_path.read_text(encoding="utf-8")
        result = self.agent.run("普通对话")
        saved = self.agent.feedback(result.task_id, 1, "新增只读证据评估模块")
        proposal = saved["code_evolution_proposal"]
        self.assertEqual(proposal["status"], "proposed_not_executed")
        self.assertTrue(Path(proposal["source_path"]).is_file())
        self.assertEqual(core_path.read_text(encoding="utf-8"), before)
        self.assertEqual(len(self.agent.evolution.list()), 1)

    def test_generative_model_still_observes_learning_candidate(self) -> None:
        self.activate_fake_model()
        result = self.agent.run("本地模型名称是 EvoMind")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertIn("learning", result.metadata)
        self.assertEqual(result.metadata["learning"]["candidate"]["statement"], "本地模型名称是 EvoMind")


class FakeLlama:
    last_kwargs = None

    def __init__(self, **kwargs) -> None:
        type(self).last_kwargs = kwargs

    def create_chat_completion(self, messages, **kwargs):
        system = messages[0]["content"] if messages else ""
        if "任务路由器" in system:
            text = json.dumps({
                "intent": "tool:calculator", "tool_arguments": {"expression": "2+2"}, "confidence": 0.9,
            })
        else:
            text = "本地 GGUF 模拟输出"
        return {
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7},
        }


class LocalGGUFAdapterTests(AgentTestCase):
    def test_missing_transformers_model_fails_clearly(self) -> None:
        model = LocalTransformersModel(HFSettings(self.root / "missing_hf"))
        with self.assertRaises(FileNotFoundError):
            model.initialize()

    def test_missing_weight_fails_clearly_without_download(self) -> None:
        model = LocalGGUFModel(GGUFSettings(self.root / "missing.gguf"))
        with self.assertRaises(FileNotFoundError) as caught:
            model.initialize()
        self.assertIn("不会自动下载", str(caught.exception))

    def test_gguf_adapter_loads_local_backend_and_routes_tool(self) -> None:
        weight = self.root / "checkpoints" / "fake.gguf"
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b"fake gguf for adapter test")
        with patch.dict(sys.modules, {"llama_cpp": SimpleNamespace(Llama=FakeLlama)}):
            model = LocalGGUFModel(GGUFSettings(weight, context_size=2048, gpu_layers=12, threads=4))
            model.initialize()
            model.load()
            self.assertEqual(model.status()["state"], ModelState.LOADED.value)
            self.assertEqual(FakeLlama.last_kwargs["n_ctx"], 2048)
            self.assertEqual(FakeLlama.last_kwargs["n_gpu_layers"], 12)
            response = model.generate(GenerationRequest("你好"))
            self.assertEqual(response.text, "本地 GGUF 模拟输出")
            self.assertEqual(response.prompt_tokens, 12)
            prediction = model.predict(ModelRequest("计算 2+2", parameters={"available_tools": ["calculator"]}))
            self.assertEqual(prediction.intent, "tool:calculator")
            self.assertEqual(prediction.parameters["expression"], "2+2")
            model.unload()
            self.assertEqual(model.status()["state"], ModelState.UNLOADED.value)

    def test_invalid_structured_model_output_becomes_unknown(self) -> None:
        self.assertEqual(
            LocalGGUFModel._extract_json('前缀 {"intent":"unknown"} 后缀')["intent"], "unknown"
        )
        with self.assertRaises(ValueError):
            LocalGGUFModel._extract_json("没有 JSON")

    def test_code_proposal_rejects_invalid_python(self) -> None:
        engine = CodeEvolutionEngine(self.root / "evolution")
        with self.assertRaises(ValueError):
            engine.propose("无效模块", "class Broken(:")


if __name__ == "__main__":
    unittest.main()
