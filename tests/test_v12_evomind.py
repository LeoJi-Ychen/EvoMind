from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent.types import TaskResult, TaskStatus, ToolResult
from artifacts.store import ArtifactStore
from decision.decision import Decision
from execution.executor import TaskExecutor
from execution.module_bus import CapabilityRequest, CognitiveModule, CognitiveModuleBus
from interfaces.cli import CLI
from interfaces.progress import ProgressMonitor
from learning.policy import BrainPolicy
from learning.reflection import FailureDiagnoser, IterationEngine
from models.generative import BaseGenerativeModel, GenerationResponse
from models.local_server import LlamaServerSettings, LocalLlamaServerModel
from network.external import ExternalGateway, ExternalRequest, LocalGenerativeAdapter
from perception.semantic import SemanticPreprocessor
from planning.planner import PlanStep, TaskPlan
from planning.task_graph import DynamicTaskGraph, TaskNode
from reasoning.base import Thought
from reasoning.ensemble import BrainEnsemble
from tools.base import BaseTool, ToolContext
from tools.registry import ToolRegistry

from tests.helpers import AgentTestCase
from tests.test_v03_local_model import FakeLocalLanguageModel


def tool_decision(name: str, **arguments) -> Decision:
    return Decision(kind="tool", tool_name=name, arguments=arguments)


class CountingModel(BaseGenerativeModel):
    architecture = "v12_counting_model"
    is_trained_language_model = True

    def __init__(self) -> None:
        super().__init__()
        self.requests = []

    def predict(self, request):
        from models.base import ModelResponse
        return ModelResponse("unknown", 0.0, source_text=request.text)

    def generate(self, request):
        self.requests.append(request)
        if request.metadata.get("purpose") == "semantic_preprocessing":
            return GenerationResponse(json.dumps({
                "standalone_input": "计算 1+1", "primary_intent": "calculate", "confidence": 0.99,
                "tool_name": "calculator", "arguments": {"expression": "1+1"},
            }, ensure_ascii=False), self.architecture)
        return GenerationResponse("本地模型回答", self.architecture)


class CoordinatedTool(BaseTool):
    def __init__(self, name: str, barrier: threading.Barrier) -> None:
        super().__init__()
        self.name = name
        self.barrier = barrier

    def execute(self, arguments, context):
        self.barrier.wait(timeout=2)
        context.notify(f"{self.name} 已完成协调执行")
        return ToolResult.ok({"formatted": f"{self.name}-result", "value": self.name})


class CaptureMemoryTool(BaseTool):
    name = "memory"

    def execute(self, arguments, context):
        return ToolResult.ok({"formatted": arguments["query"], "query": arguments["query"]})


class ActivityTool(BaseTool):
    maximum_active = 0
    active = 0
    lock = threading.Lock()

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name

    def execute(self, arguments, context):
        with self.lock:
            type(self).active += 1
            type(self).maximum_active = max(type(self).maximum_active, type(self).active)
        time.sleep(0.03)
        with self.lock:
            type(self).active -= 1
        return ToolResult.ok({"formatted": self.name})


class DeadlineTool(BaseTool):
    name = "calculator"

    def execute(self, arguments, context):
        time.sleep(0.04)
        context.check_active()
        return ToolResult.ok({"formatted": "不应到达"})


class DynamicGraphTests(unittest.TestCase):
    def test_forward_dependencies_suspend_resume_and_bounded_retry(self) -> None:
        graph = DynamicTaskGraph()
        graph.add(TaskNode("second", "保存", tool_decision("memory"), depends_on=["first"]))
        graph.add(TaskNode("first", "计算", tool_decision("calculator")))
        self.assertEqual([step.step_id for step in graph.to_plan().steps], ["first", "second"])
        self.assertEqual(graph.blocked_nodes(), {"second": ["first"], "first": []})
        graph.suspend("first")
        graph.resume("first")
        graph.start("first")
        graph.complete("first", "42")
        graph.start("second")
        graph.fail("second", "模拟失败")
        graph.retry("second", max_revisions=1)
        graph.start("second")
        graph.complete("second", "saved")
        self.assertEqual(graph.nodes["second"].revisions, 1)
        self.assertEqual(graph.nodes["second"].status, TaskStatus.SUCCESS)

    def test_missing_dependencies_and_cycles_are_rejected_atomically(self) -> None:
        graph = DynamicTaskGraph()
        graph.add(TaskNode("a", "A", Decision(kind="response", response="A")))
        graph.add(TaskNode("b", "B", Decision(kind="response", response="B"), depends_on=["a"]))
        graph.nodes["a"].depends_on.append("b")
        with self.assertRaisesRegex(ValueError, "依赖环"):
            graph.add(TaskNode("c", "C", Decision(kind="response", response="C")))
        self.assertNotIn("c", graph.nodes)
        with self.assertRaisesRegex(ValueError, "依赖节点不存在"):
            DynamicTaskGraph.from_plan(TaskPlan([
                PlanStep("bad", tool_decision("calculator"), ["missing"]),
            ]))

    def test_independent_read_only_steps_actually_run_in_parallel(self) -> None:
        registry = ToolRegistry()
        barrier = threading.Barrier(2)
        registry.register(CoordinatedTool("file_read", barrier))
        registry.register(CoordinatedTool("file_search", barrier))
        registry.register(CaptureMemoryTool())
        plan = TaskPlan([
            PlanStep("first", tool_decision("file_read", path="a.txt")),
            PlanStep("second", tool_decision("file_search", pattern="*.txt")),
            PlanStep("third", tool_decision("memory", action="search", query="{{first}}"), ["first", "second"]),
        ])
        events = []
        result = TaskExecutor(registry, timeout_seconds=5, max_parallel_steps=2).execute(
            plan, ToolContext(), "parallel", "parallel", on_progress=events.append,
        )
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertEqual(result.steps[-1].attempts[0].data["query"], "file_read-result")
        self.assertEqual([node["status"] for node in result.metadata["task_graph"]["nodes"]], ["success"] * 3)
        self.assertTrue(any(event.kind == "tool_progress" for event in events))
        self.assertTrue(all(step.duration_seconds is not None for step in result.steps))

    def test_side_effect_modules_remain_sequential(self) -> None:
        ActivityTool.maximum_active = ActivityTool.active = 0
        registry = ToolRegistry()
        registry.register(ActivityTool("file_write"))
        registry.register(ActivityTool("memory"))
        result = TaskExecutor(registry, timeout_seconds=5, max_parallel_steps=4).execute(TaskPlan([
            PlanStep("write", tool_decision("file_write", path="x", content="y")),
            PlanStep("save", tool_decision("memory", action="add", content="y")),
        ]), ToolContext(), "serial", "serial")
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertEqual(ActivityTool.maximum_active, 1)

    def test_cooperative_deadline_and_cancellation(self) -> None:
        registry = ToolRegistry()
        registry.register(DeadlineTool())
        context = ToolContext(deadline=time.monotonic() + 0.01)
        result = TaskExecutor(registry, timeout_seconds=5).execute(TaskPlan([
            PlanStep("deadline", tool_decision("calculator", expression="1+1")),
        ]), context, "deadline", "deadline")
        self.assertEqual(result.status, TaskStatus.TIMEOUT)
        self.assertEqual(result.steps[0].attempts[0].code, "TIMEOUT")
        cancellation = threading.Event()
        cancellation.set()
        cancelled = TaskExecutor(registry).execute(TaskPlan([
            PlanStep("cancel", tool_decision("calculator", expression="1+1")),
        ]), ToolContext(cancellation=cancellation), "cancel", "cancel")
        self.assertEqual(cancelled.status, TaskStatus.CANCELLED)


class ModuleAndArtifactTests(AgentTestCase):
    def test_module_bus_controls_real_tool_execution_and_metrics(self) -> None:
        self.agent.module_bus.suspend("calculator")
        blocked = self.agent.run("计算 1+1")
        self.assertEqual(blocked.status, TaskStatus.FAILED)
        self.assertIn("不存在或已禁用", blocked.output)
        self.agent.module_bus.resume("calculator")
        self.assertEqual(self.agent.run("计算 1+1").status, TaskStatus.SUCCESS)
        self.assertEqual(self.agent.module_bus.status()["calculator"]["calls"], 1)
        bus = CognitiveModuleBus()
        bus.register(CognitiveModule("reader", ["read"], lambda payload: payload["text"]))
        self.assertEqual(bus.request(CapabilityRequest("read", {"text": "ok"})), "ok")
        bus.suspend("reader")
        with self.assertRaises(LookupError):
            bus.request(CapabilityRequest("read", {}))

    def test_artifact_versions_integrity_persistence_and_access_control(self) -> None:
        root = self.root / "workspace"
        path = root / "story.md"
        path.write_text("版本一", encoding="utf-8")
        store = ArtifactStore(self.root / "data" / "artifacts.db", [root])
        first = store.register(path, "task1", {"source_tool": "narrative_write"})
        path.write_text("版本二", encoding="utf-8")
        second = store.register(path, "task2")
        self.assertEqual(first["artifact_id"], second["artifact_id"])
        self.assertEqual((first["version"], second["version"]), (1, 2))
        self.assertFalse(store.verify(first["artifact_id"], 1)["integrity_verified"])
        self.assertTrue(store.verify(first["artifact_id"])["integrity_verified"])
        reopened = ArtifactStore(self.root / "data" / "artifacts.db", [root])
        self.assertEqual(len(reopened.list(kind="md")), 2)
        outside = self.root / "outside.md"
        outside.write_text("越权", encoding="utf-8")
        with self.assertRaises(PermissionError):
            reopened.register(outside)

    def test_real_file_task_registers_and_verifies_artifact(self) -> None:
        result = self.agent.run("写入文件 artifact.txt 内容 真实内容")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        artifact = result.metadata["artifacts"][0]
        self.assertTrue(self.agent.artifacts.verify(artifact["artifact_id"])["integrity_verified"])
        self.assertIn("不是语义或媒体质量认证", artifact["metadata"]["validation_scope"])


class ExternalAndReflectionTests(AgentTestCase):
    def test_external_gateway_absent_and_approved_local_adapter(self) -> None:
        self.assertEqual(self.agent.request_external_help("给一个提示")["status"], "unavailable")
        model = CountingModel()
        self.agent.external_gateway.register(LocalGenerativeAdapter(model, "test_adviser", ["reasoning"]))
        denied = self.agent.request_external_help("给一个提示")
        self.assertEqual(denied["status"], "unavailable")
        response = self.agent.external_gateway.request(ExternalRequest(
            "只提供方法", "reasoning", context="最小上下文", allow_learning=True,
        ), approved=True)
        self.assertEqual(response["status"], "unverified")
        self.assertIsInstance(model.requests[0].metadata["deadline"], float)
        records = [json.loads(line) for line in self.agent.external_gateway.log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(records[-1]["status"], "unverified")
        self.assertNotIn("最小上下文", json.dumps(records, ensure_ascii=False))
        with self.assertRaises(PermissionError):
            self.agent.external_gateway.request(ExternalRequest(
                "敏感数据", "reasoning", data_sensitivity="private",
            ), approved=True)
        self.assertEqual(self.agent.external_gateway.adapters["test_adviser"].name, "test_adviser")

    def test_failure_diagnosis_does_not_bypass_safety_or_fake_training(self) -> None:
        failed = TaskResult("before", "原始目标", TaskStatus.FAILED, "失败", error="路径未授权")
        report = FailureDiagnoser().diagnose(failed)
        self.assertEqual(report.category, "permission_or_safety")

        class RetryAgent:
            def __init__(self):
                from configs.settings import DEFAULT_CONFIG
                import copy
                self.config = type("Config", (), {"values": copy.deepcopy(DEFAULT_CONFIG)})()
                self.calls = 0

            def run(self, text, _allow_reflection=False):
                self.calls += 1
                return TaskResult("after", text, TaskStatus.SUCCESS, "真实重试结果")

        agent = RetryAgent()
        iteration = IterationEngine().improve(agent, TaskResult("before", "原始目标", TaskStatus.FAILED, "失败", error="模型规划异常"))
        self.assertTrue(iteration.improved)
        self.assertEqual(agent.calls, 1)
        self.assertIn("不代表神经网络权重已更新", iteration.metadata["validation"])
        safe = IterationEngine().improve(agent, failed)
        self.assertFalse(safe.improved)


class BackendEnvironmentTests(unittest.TestCase):
    def test_cuda_library_path_is_scoped_to_local_server_child(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            library = root / "cuda"
            library.mkdir()
            model = LocalLlamaServerModel(LlamaServerSettings(
                root / "server.exe", root / "model.gguf",
                cuda_library_paths=(library,), auto_detect_cuda_libraries=False,
            ))
            original = os.environ.get("PATH", "")
            environment = model._subprocess_environment()
            self.assertTrue(environment["PATH"].startswith(str(library)))
            self.assertEqual(os.environ.get("PATH", ""), original)
            with patch("subprocess.run", return_value=SimpleNamespace(
                returncode=0, stdout="Available devices:\n CUDA0: Test GPU", stderr="",
            )) as run:
                self.assertIn("CUDA0", model._detect_devices(environment))
                self.assertEqual(run.call_args.kwargs["env"], environment)


class ModelSwitchTests(AgentTestCase):
    def test_switch_unloads_previous_before_loading_candidate(self) -> None:
        from models.base import BaseModel
        original = self.agent.model
        observed = []

        class ProbeModel(BaseModel):
            def predict(self, request):
                return None

            def load(self, checkpoint=None):
                observed.append(original.status()["state"])
                super().load(checkpoint)

        self.agent.models.register("switch_probe", ProbeModel)
        self.agent.switch_model("switch_probe")
        self.assertEqual(observed, ["unloaded"])
        self.assertEqual(self.agent.model.status()["state"], "loaded")
        self.assertIn("qwen3_5_9b", self.agent.models.names())
        self.assertIn("qwen3_8b", self.agent.models.names())

    def test_failed_candidate_restores_previous_model(self) -> None:
        from models.base import BaseModel
        previous = self.agent.model

        class BrokenModel(BaseModel):
            def predict(self, request):
                return None

            def load(self, checkpoint=None):
                raise RuntimeError("模拟候选加载失败")

        self.agent.models.register("broken", BrokenModel)
        with self.assertRaisesRegex(RuntimeError, "模拟候选加载失败"):
            self.agent.switch_model("broken")
        self.assertIs(self.agent.model, previous)
        self.assertEqual(previous.status()["state"], "loaded")
        self.assertEqual(self.agent.config.values["model_type"], "rule_based")


    def test_missing_model_startup_failure_releases_log_handle(self) -> None:
        from agent.core import LocalAgent
        from tests.helpers import make_config
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = make_config(
                root, model_type="local_llama_server",
                llama_server_executable=str(project / "checkpoints" / "llama-b12803" / "llama-server.exe"),
                server_model_path=str(root / "missing.gguf"),
            )
            with self.assertRaises(FileNotFoundError):
                LocalAgent(config)
            self.assertTrue(config.log_file.is_file())
            config.log_file.unlink()
            self.assertFalse(config.log_file.exists())


class PerformanceFeatureTests(AgentTestCase):
    def test_compound_input_cannot_bypass_planner_when_primary_intent_is_simple(self) -> None:
        from tests.test_v07_model_dominant import DominantFakeModel

        class CompoundPrimaryModel(DominantFakeModel):
            def generate(self, request):
                if request.metadata.get("purpose") == "semantic_preprocessing":
                    return GenerationResponse(json.dumps({
                        "standalone_input": "计算 5+6，然后记住结果",
                        "primary_intent": "calculate", "confidence": 0.97,
                        "tool_name": "calculator", "arguments": {"expression": "5+6"},
                    }, ensure_ascii=False), self.architecture)
                return super().generate(request)

        self.agent.models.register("compound_primary", CompoundPrimaryModel)
        self.agent.switch_model("compound_primary")
        self.agent.config.values.update(
            semantic_preprocessing_enabled=True, model_planning_enabled=True,
            model_evaluation_enabled=True, fast_path_enabled=True,
        )
        result = self.agent.run("计算 5+6，然后记住结果")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertTrue(result.metadata["model_plan"]["applied"])
        self.assertEqual([step.tool_name for step in result.steps], ["calculator", "memory"])
        self.assertEqual(result.steps[0].attempts[0].data["value"], 11)
        self.assertIn("11", result.steps[1].attempts[0].data["item"]["content"])

    def test_semantic_cache_isolated_and_invalidated_by_evidence(self) -> None:
        model = CountingModel()
        preprocessor = SemanticPreprocessor(model, self.root / "missing_rules.json", cache_enabled=True)
        thought = Thought("计算 1+1")
        first = preprocessor.preprocess("计算 1+1", [], None, thought, "task1")
        first.arguments["expression"] = "篡改"
        second = preprocessor.preprocess("计算 1+1", [], None, thought, "task2")
        self.assertTrue(second.cache_hit)
        self.assertEqual(second.arguments["expression"], "1+1")
        self.assertEqual(len(model.requests), 1)
        from reasoning.base import Insight
        thought.insights.append(Insight("knowledge_association", "新证据", 0.8, evidence=[{"content": "新的资料"}]))
        third = preprocessor.preprocess("计算 1+1", [], None, thought, "task3")
        self.assertFalse(third.cache_hit)
        self.assertEqual(len(model.requests), 2)

    def test_explicit_math_fast_path_does_not_call_model(self) -> None:
        self.agent.models.register("counting", CountingModel)
        self.agent.switch_model("counting")
        self.agent.config.values["fast_path_enabled"] = True
        result = self.agent.run("计算 2*(3+4)")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertEqual(result.steps[0].attempts[0].data["value"], 14)
        self.assertTrue(result.metadata["fast_path"]["used"])
        self.assertEqual(self.agent.model.requests, [])

    def test_short_dialogue_uses_one_brain_and_complex_dialogue_uses_deliberation(self) -> None:
        model = FakeLocalLanguageModel()
        ensemble = BrainEnsemble(model, BrainPolicy(self.root / "brains.json"), fast_mode=True)
        try:
            short = ensemble.respond("你好", Thought("你好"), "abcdef123456")
            self.assertEqual(short.mode, "fast")
            self.assertEqual(len(short.candidates), 1)
            self.assertEqual(len(model.requests), 1)
            complex_result = ensemble.respond("请分析证据和结论之间的关系，指出互补观点和不确定性。" * 5, Thought("复杂"), "abcdef123456")
            self.assertEqual(complex_result.mode, "deliberative")
            self.assertEqual(len(complex_result.candidates), 3)
            requested = ensemble.respond("比较多个观点", Thought("复杂"), "abcdef123456", deliberate=True)
            self.assertEqual(len(requested.candidates), 3)
        finally:
            ensemble.close()

    def test_cli_reports_actual_stage_step_elapsed_and_heartbeat(self) -> None:
        output = io.StringIO()
        with redirect_stdout(output):
            result = CLI(self.agent)._run_task("计算 1+1")
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertIn("阶段 6/8", output.getvalue())
        self.assertIn("步骤 step_1：calculator", output.getvalue())
        self.assertIn("任务结束：success", output.getvalue())
        monitor = ProgressMonitor(interval_seconds=0.01, immediate=False)
        with patch("builtins.print") as printed:
            monitor.start("task", "长任务")
            monitor(type("Event", (), {"elapsed_seconds": 0.1, "message": "编写分场 1/4"})())
            time.sleep(0.035)
            monitor.stop("success")
        messages = [str(call.args[0]) for call in printed.call_args_list]
        self.assertTrue(any("进行中" in message and "编写分场 1/4" in message for message in messages))


if __name__ == "__main__":
    unittest.main()
