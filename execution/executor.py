from __future__ import annotations

import time
from typing import Any, Callable

from agent.types import StepRecord, TaskResult, TaskStatus, ToolResult
from agent.utils import display_text, local_timestamp
from evaluation.evaluator import ResultEvaluator
from planning.planner import PlanStep, TaskPlan
from tools.base import ToolContext
from tools.registry import ToolRegistry


class TaskExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        max_steps: int = 12,
        max_retries: int = 1,
        timeout_seconds: float = 30.0,
        evaluator: ResultEvaluator | None = None,
    ) -> None:
        self.registry = registry
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.evaluator = evaluator or ResultEvaluator()

    def execute(
        self,
        plan: TaskPlan,
        context: ToolContext,
        task_id: str,
        user_input: str,
        on_step: Callable[[StepRecord], None] | None = None,
    ) -> TaskResult:
        started_monotonic = time.monotonic()
        started_at = local_timestamp()
        records: list[StepRecord] = []
        outputs: dict[str, str] = {}
        invocation_count = 0
        interrupted: TaskStatus | None = None
        terminal_error: str | None = None

        for step in plan.steps:
            interrupted = self._interruption(context, started_monotonic)
            if interrupted:
                terminal_error = "任务已取消" if interrupted == TaskStatus.CANCELLED else "任务执行超时"
                break
            record = StepRecord(step.step_id, step.decision.tool_name, dict(step.decision.arguments))
            record.started_at = local_timestamp()
            records.append(record)
            if any(dependency not in outputs for dependency in step.depends_on):
                record.status = TaskStatus.FAILED
                record.error = "前置步骤未成功，当前步骤已跳过"
                record.finished_at = local_timestamp()
                terminal_error = record.error
                break
            if step.decision.kind == "response":
                output = step.decision.response or ""
                record.status = TaskStatus.SUCCESS if step.decision.supported else TaskStatus.FAILED
                record.error = None if step.decision.supported else output
                record.finished_at = local_timestamp()
                if step.decision.supported:
                    outputs[step.step_id] = output
                else:
                    terminal_error = output
                if on_step:
                    on_step(record)
                if not step.decision.supported:
                    break
                continue

            arguments = self._resolve_arguments(step, outputs)
            record.arguments = arguments
            record.status = TaskStatus.RUNNING
            for attempt in range(self.max_retries + 1):
                interrupted = self._interruption(context, started_monotonic)
                if interrupted:
                    terminal_error = "任务已取消" if interrupted == TaskStatus.CANCELLED else "任务执行超时"
                    break
                if invocation_count >= self.max_steps:
                    record.status = TaskStatus.FAILED
                    record.error = f"已达到最大工具执行步数 {self.max_steps}"
                    terminal_error = record.error
                    break
                invocation_count += 1
                try:
                    tool = self.registry.get(step.decision.tool_name or "")
                    result = tool.run(arguments, context)
                except Exception as exc:
                    result = ToolResult.fail(str(exc), "TOOL_NOT_AVAILABLE")
                record.attempts.append(result)
                if self._interruption(context, started_monotonic):
                    interrupted = self._interruption(context, started_monotonic)
                    terminal_error = "任务已取消" if interrupted == TaskStatus.CANCELLED else "任务执行超时"
                    break
                if result.success:
                    record.status = TaskStatus.SUCCESS
                    outputs[step.step_id] = display_text(result.data)
                    terminal_error = None
                    break
                record.error = result.error
                if result.code == "OPERATION_CANCELLED":
                    interrupted = TaskStatus.CANCELLED
                    terminal_error = result.error
                    break
                record.status = TaskStatus.FAILED
                terminal_error = result.error
                if attempt < self.max_retries:
                    time.sleep(0)
            else:
                record.status = TaskStatus.FAILED

            if interrupted:
                record.status = interrupted
                record.error = terminal_error
            elif record.status != TaskStatus.SUCCESS:
                record.status = TaskStatus.FAILED
            record.finished_at = local_timestamp()
            if on_step:
                on_step(record)
            if record.status != TaskStatus.SUCCESS:
                break

        status, evaluation_error = self.evaluator.evaluate(records, interrupted)
        output_parts = [f"{step_id}：{output}" for step_id, output in outputs.items()]
        if len(outputs) == 1:
            output = next(iter(outputs.values()))
        else:
            output = "\n".join(output_parts)
        error = terminal_error or evaluation_error
        if status != TaskStatus.SUCCESS and error and error not in output:
            output = f"{output}\n错误：{error}".strip()
        result = TaskResult(
            task_id=task_id, user_input=user_input, status=status, output=output,
            steps=records, started_at=started_at, finished_at=local_timestamp(), error=error,
        )
        return result

    def _interruption(self, context: ToolContext, started: float) -> TaskStatus | None:
        if context.cancellation.is_set():
            return TaskStatus.CANCELLED
        if time.monotonic() - started >= self.timeout_seconds:
            return TaskStatus.TIMEOUT
        return None

    def _resolve_arguments(self, step: PlanStep, outputs: dict[str, str]) -> dict[str, Any]:
        previous = step.depends_on[-1] if step.depends_on else None

        def resolve(value: Any) -> Any:
            if isinstance(value, str):
                result = value.replace("{{previous}}", outputs.get(previous or "", ""))
                for step_id, output in outputs.items():
                    result = result.replace("{{" + step_id + "}}", output)
                return result
            if isinstance(value, list):
                return [resolve(item) for item in value]
            if isinstance(value, dict):
                return {key: resolve(item) for key, item in value.items()}
            return value

        return {key: resolve(value) for key, value in step.decision.arguments.items()}
