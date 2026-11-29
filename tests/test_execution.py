from __future__ import annotations

import threading
import time
import unittest

from agent.types import TaskStatus, ToolResult
from decision.decision import Decision
from execution.executor import TaskExecutor
from planning.planner import PlanStep, TaskPlan
from tools.base import BaseTool, ToolContext
from tools.registry import ToolRegistry

from tests.helpers import AgentTestCase


class FlakyTool(BaseTool):
    name = "flaky"

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        self.calls += 1
        if self.calls == 1:
            return ToolResult.fail("临时失败", "TEMPORARY")
        return ToolResult.ok({"formatted": "重试成功"})


class SlowTool(BaseTool):
    name = "slow"

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        time.sleep(0.03)
        return ToolResult.ok({"formatted": "完成"})


class AlwaysFailTool(BaseTool):
    name = "always_fail"

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        return ToolResult.fail("失败")


def tool_plan(name: str) -> TaskPlan:
    return TaskPlan([PlanStep("step_1", Decision(kind="tool", tool_name=name))])


class ExecutionTests(AgentTestCase):
    def test_retry_can_recover(self) -> None:
        registry = ToolRegistry()
        tool = FlakyTool()
        registry.register(tool)
        executor = TaskExecutor(registry, max_steps=3, max_retries=1, timeout_seconds=2)
        result = executor.execute(tool_plan("flaky"), ToolContext(), "retry", "retry")
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertEqual(tool.calls, 2)
        self.assertEqual(len(result.steps[0].attempts), 2)

    def test_unclassified_execution_error_does_not_restart_expensive_work(self) -> None:
        registry = ToolRegistry()
        tool = FlakyTool()
        tool.execute = lambda arguments, context: ToolResult.fail("直接异常", "EXECUTION_ERROR")
        registry.register(tool)
        result = TaskExecutor(registry, max_steps=8, max_retries=5, timeout_seconds=0).execute(
            tool_plan("flaky"), ToolContext(), "failure", "failure",
        )
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertEqual(len(result.steps[0].attempts), 1)
        self.assertIn("直接异常", result.error)

    def test_max_steps_stops_retries(self) -> None:
        registry = ToolRegistry()
        tool = AlwaysFailTool()
        registry.register(tool)
        executor = TaskExecutor(registry, max_steps=1, max_retries=3, timeout_seconds=2)
        result = executor.execute(tool_plan("always_fail"), ToolContext(), "limit", "limit")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertEqual(len(result.steps[0].attempts), 1)
        self.assertIn("最大工具执行步数", result.error)

    def test_cancellation(self) -> None:
        executor = TaskExecutor(ToolRegistry(), max_steps=2, max_retries=0, timeout_seconds=2)
        cancellation = threading.Event()
        cancellation.set()
        result = executor.execute(tool_plan("none"), ToolContext(cancellation=cancellation), "cancel", "cancel")
        self.assertEqual(result.status, TaskStatus.CANCELLED)

    def test_timeout_is_checked_after_synchronous_tool(self) -> None:
        registry = ToolRegistry()
        registry.register(SlowTool())
        executor = TaskExecutor(registry, max_steps=2, max_retries=0, timeout_seconds=0.001)
        result = executor.execute(tool_plan("slow"), ToolContext(), "timeout", "timeout")
        self.assertEqual(result.status, TaskStatus.TIMEOUT)
        self.assertEqual(len(result.steps[0].attempts), 1)

    def test_agent_cancel_method(self) -> None:
        self.agent.cancel()
        self.assertTrue(self.agent._cancellation.is_set())
        result = self.agent.run("计算 1+1")
        self.assertEqual(result.status, TaskStatus.SUCCESS)


if __name__ == "__main__":
    unittest.main()
