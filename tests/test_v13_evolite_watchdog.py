from __future__ import annotations

import importlib.util
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent.types import TaskStatus, ToolResult
from execution.executor import TaskExecutor
from execution.watchdog import ExecutionWatchdog
from models.base import ModelState
from models.generative import GenerationRequest
from models.local_server import LlamaServerSettings, LocalLlamaServerModel
from planning.planner import PlanStep, TaskPlan
from decision.decision import Decision
from tools.base import BaseTool, ToolContext
from tools.registry import ToolRegistry


class ForwardTool(BaseTool):
    name = "file_read"

    def execute(self, arguments, context):
        for index in range(8):
            time.sleep(0.03)
            context.check_active()
            context.notify(f"实际片段 {index + 1}/8")
        return ToolResult.ok({"formatted": "持续前进完成"})


class StallingTool(BaseTool):
    name = "file_read"

    def execute(self, arguments, context):
        for _ in range(50):
            time.sleep(0.01)
            context.check_active()
        return ToolResult.ok({"formatted": "不应到达"})


class RepeatedFailureTool(BaseTool):
    name = "file_read"

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def execute(self, arguments, context):
        self.calls += 1
        return ToolResult.fail("相同错误", "SAME_ERROR")


class ForwardProgressTests(unittest.TestCase):
    def test_heartbeats_and_stall_recovery(self) -> None:
        now = [0.0]
        watchdog = ExecutionWatchdog(2.0, clock=lambda: now[0])
        watchdog.heartbeat("token")
        now[0] = 1.0
        self.assertFalse(watchdog.check_stalled())
        now[0] = 3.0
        self.assertTrue(watchdog.check_stalled())
        self.assertIn("token", watchdog.reason)
        watchdog.heartbeat("late_result")
        self.assertTrue(watchdog.stalled)
        watchdog.recover()
        self.assertFalse(watchdog.stalled)
        self.assertEqual(watchdog.recovery_count, 1)
        watchdog.stop()

    def test_forward_progress_has_no_total_duration_cap(self) -> None:
        watchdog = ExecutionWatchdog(0.08, 0.01).start()
        registry = ToolRegistry()
        registry.register(ForwardTool())
        try:
            result = TaskExecutor(registry, timeout_seconds=0, step_timeout_seconds=0).execute(
                TaskPlan([PlanStep("forward", Decision(kind="tool", tool_name="file_read", arguments={"path": "a"}))]),
                ToolContext(watchdog=watchdog), "forward", "forward",
            )
            self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
            self.assertGreaterEqual(result.steps[0].duration_seconds, 0.2)
            self.assertFalse(watchdog.stalled)
            self.assertGreater(result.metadata["watchdog"]["heartbeat_count"], 8)
        finally:
            watchdog.stop()

    def test_stall_skips_dependents_but_continues_independent_step(self) -> None:
        watchdog = ExecutionWatchdog(0.04, 0.005).start()
        registry = ToolRegistry()
        registry.register(StallingTool())
        plan = TaskPlan([
            PlanStep("stall", Decision(kind="tool", tool_name="file_read", arguments={"path": "a"})),
            PlanStep("dependent", Decision(kind="tool", tool_name="memory", arguments={}), ["stall"]),
            PlanStep("fallback", Decision(kind="response", response="独立回退步骤已执行")),
        ])
        try:
            result = TaskExecutor(registry, timeout_seconds=0, step_timeout_seconds=0).execute(
                plan, ToolContext(watchdog=watchdog), "stall", "stall",
            )
            self.assertEqual(result.status, TaskStatus.TIMEOUT)
            self.assertEqual([step.status for step in result.steps], [TaskStatus.TIMEOUT, TaskStatus.SKIPPED, TaskStatus.SUCCESS])
            self.assertIn("独立回退步骤已执行", result.output)
            self.assertTrue(result.metadata["continued_after_loop"])
            self.assertGreaterEqual(result.metadata["watchdog"]["recovery_count"], 1)
        finally:
            watchdog.stop()

    def test_repeated_failure_loop_has_hard_iteration_limit(self) -> None:
        tool = RepeatedFailureTool()
        registry = ToolRegistry()
        registry.register(tool)
        plan = TaskPlan([
            PlanStep("loop", Decision(kind="tool", tool_name="file_read", arguments={"path": "a"})),
            PlanStep("fallback", Decision(kind="response", response="循环后的独立步骤")),
        ])
        result = TaskExecutor(registry, max_retries=10, timeout_seconds=0, step_timeout_seconds=0).execute(
            plan, ToolContext(), "loop", "loop",
        )
        self.assertEqual(tool.calls, 2)
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("LOOP_DETECTED", [attempt.code for attempt in result.steps[0].attempts])
        self.assertIn("循环后的独立步骤", result.output)


class StreamingHandler(BaseHTTPRequestHandler):
    delay = 0.0
    stall_after_first = False

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length))
        assert request["stream"] is True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for index, text in enumerate(("本地", "推理", "完成")):
            event = {"choices": [{"delta": {"content": text}, "finish_reason": None}]}
            try:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionAbortedError):
                return
            if index == 0 and self.stall_after_first:
                time.sleep(0.15)
            elif self.delay:
                time.sleep(self.delay)
        try:
            self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":3}}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionAbortedError):
            pass

    def log_message(self, format, *args) -> None:
        pass


class StreamingTests(unittest.TestCase):
    def test_streaming_progress_is_not_a_total_timeout(self) -> None:
        StreamingHandler.delay = 0.1
        StreamingHandler.stall_after_first = False
        server = ThreadingHTTPServer(("127.0.0.1", 0), StreamingHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        model = LocalLlamaServerModel(LlamaServerSettings(Path("unused"), Path("unused"), request_timeout=0.2))
        model._state = ModelState.LOADED
        model._port = server.server_address[1]
        observed = []
        try:
            started = time.monotonic()
            response = model.generate(GenerationRequest("test", max_tokens=8, metadata={"progress_callback": observed.append}))
            self.assertGreaterEqual(time.monotonic() - started, 0.2)
            self.assertEqual(response.text, "本地推理完成")
            self.assertEqual(observed, [1, 2, 3])
            self.assertTrue(response.metadata["streaming"])
            self.assertEqual(response.completion_tokens, 3)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=1)

    def test_streaming_without_data_raises_no_progress_timeout(self) -> None:
        StreamingHandler.delay = 0.0
        StreamingHandler.stall_after_first = True
        server = ThreadingHTTPServer(("127.0.0.1", 0), StreamingHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        model = LocalLlamaServerModel(LlamaServerSettings(Path("unused"), Path("unused"), request_timeout=0.03))
        model._state = ModelState.LOADED
        model._port = server.server_address[1]
        try:
            with self.assertRaises(TimeoutError):
                model.generate(GenerationRequest("test", max_tokens=8))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=1)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "EvoLite 需要 PyTorch")
class EvoLiteArchitectureTests(unittest.TestCase):
    def test_forward_shape_and_real_gradient(self) -> None:
        import torch
        from models.evolite import EvoLiteConfig, EvoLiteRouterNetwork
        config = EvoLiteConfig(vocab_size=128, embedding_dim=8, hidden_dim=16, experts=2, max_length=8, feature_dim=128, sequence_enabled=True)
        network = EvoLiteRouterNetwork(config, ["calculate", "help"])
        ids = torch.tensor([[1, 2, 3, 0, 0, 0, 0, 0], [1, 4, 5, 6, 0, 0, 0, 0]])
        logits, experts = network.forward(ids)
        self.assertEqual(logits.shape, (2, 2))
        self.assertEqual(experts.shape, (2, 8, 2))
        logits.sum().backward()
        self.assertIsNotNone(network.classifier.weight.grad)
        self.assertLess(sum(parameter.numel() for parameter in network.parameters()), 20_000)

    def test_training_save_load_and_report(self) -> None:
        from learning.evolite import EvoLiteTrainer
        from models.base import ModelRequest
        from models.evolite import EvoLiteModel, EvoLiteSettings
        samples = [
            {"text": "现在几点", "intent": "datetime", "split": "train"},
            {"text": "当前时间", "intent": "datetime", "split": "train"},
            {"text": "今天日期", "intent": "datetime", "split": "train"},
            {"text": "帮助", "intent": "help", "split": "train"},
            {"text": "使用帮助", "intent": "help", "split": "train"},
            {"text": "可用命令", "intent": "help", "split": "train"},
            {"text": "本地时间是几点", "intent": "datetime", "split": "test"},
            {"text": "current time", "intent": "datetime", "split": "test"},
            {"text": "你能做什么", "intent": "help", "split": "test"},
            {"text": "what commands", "intent": "help", "split": "test"},
            {"text": "随便处理这些事情", "intent": "unknown", "split": "train"},
            {"text": "如何处理那个东西", "intent": "unknown", "split": "train"},
            {"text": "do something impossible", "intent": "unknown", "split": "test"},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "router.pt"
            report = EvoLiteTrainer(
                EvoLiteSettings(checkpoint_path=output), epochs=3, batch_size=2, device="cpu",
            ).train(samples)
            self.assertTrue(report["optimizer_updated_parameters"])
            self.assertTrue(output.is_file())
            self.assertTrue(output.with_suffix(".training.json").is_file())
            model = EvoLiteModel(EvoLiteSettings(checkpoint_path=output))
            model.initialize()
            model.load()
            self.assertEqual(model.status()["state"], "loaded")
            model.predict(ModelRequest(text="帮助"))
            self.assertIn("confidence", model.last_diagnostics)
            self.assertLess(output.stat().st_size, 2_000_000)


class EvoLiteRoutingTests(unittest.TestCase):
    def test_no_argument_route_and_uncertain_fallback(self) -> None:
        from agent.core import LocalAgent
        from models.base import BaseModel, ModelResponse
        from tests.helpers import make_config
        from tests.test_v03_local_model import FakeLocalLanguageModel

        class RouterStub(BaseModel):
            def __init__(self, intent):
                super().__init__()
                self.intent = intent

            def predict(self, request):
                return ModelResponse(self.intent, 0.99, reasoning="EvoLite stub")

        with tempfile.TemporaryDirectory() as temporary:
            agent = LocalAgent(make_config(Path(temporary), semantic_preprocessing_enabled=False, fast_path_enabled=True))
            try:
                agent.evolite_router = RouterStub("datetime")
                result = agent.run("现在本地时间是几点")
                self.assertEqual(result.status, TaskStatus.SUCCESS)
                self.assertEqual(result.metadata["fast_path"]["backend"], "evolite")
                agent.models.register("fake_llm", FakeLocalLanguageModel)
                agent.switch_model("fake_llm")
                agent.evolite_router = RouterStub("unknown")
                fallback = agent.run("请分析一个开放问题")
                self.assertEqual(fallback.status, TaskStatus.SUCCESS)
                self.assertGreater(len(agent.model.requests), 0)
            finally:
                agent.close()

    def test_main_model_loads_only_when_fallback_needs_it(self) -> None:
        from agent.core import LocalAgent
        from models.base import ModelResponse
        from models.generative import BaseGenerativeModel, GenerationResponse
        from tests.helpers import make_config

        class LazyModel(BaseGenerativeModel):
            def __init__(self):
                super().__init__()
                self.loads = 0
                self.generations = 0

            def load(self, checkpoint=None):
                self.loads += 1
                super().load(checkpoint)

            def predict(self, request):
                return ModelResponse("unknown", 0.0)

            def generate(self, request):
                self.generations += 1
                return GenerationResponse("按需加载后的回答", self.architecture)

        with tempfile.TemporaryDirectory() as temporary:
            agent = LocalAgent(make_config(
                Path(temporary), lazy_main_model=True, semantic_preprocessing_enabled=False, fast_path_enabled=True,
            ))
            try:
                agent.models.register("lazy", LazyModel)
                agent.switch_model("lazy")
                self.assertEqual(agent.model.status()["state"], "unloaded")
                self.assertEqual(agent.run("帮助").status, TaskStatus.SUCCESS)
                self.assertEqual(agent.model.loads, 0)
                result = agent.run("你好")
                self.assertEqual(result.status, TaskStatus.SUCCESS)
                self.assertEqual(agent.model.loads, 1)
                self.assertGreater(agent.model.generations, 0)
            finally:
                agent.close()

    def test_file_write_is_not_directly_approved_by_evolite(self) -> None:
        from agent.core import LocalAgent
        from models.base import BaseModel, ModelResponse
        from tests.helpers import make_config

        class WriteStub(BaseModel):
            def predict(self, request):
                return ModelResponse("file_write", 0.99, {"path": "note.txt", "content": "安全路径"})

        with tempfile.TemporaryDirectory() as temporary:
            agent = LocalAgent(make_config(Path(temporary), semantic_preprocessing_enabled=False, fast_path_enabled=True))
            try:
                agent.evolite_router = WriteStub()
                result = agent.run("写入文件 note.txt 内容 安全路径")
                self.assertEqual(result.status, TaskStatus.SUCCESS)
                self.assertNotIn("fast_path", result.metadata)
            finally:
                agent.close()


if __name__ == "__main__":
    unittest.main()
