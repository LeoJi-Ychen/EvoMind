from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Callable

from agent.progress import ProgressEvent
from agent.types import StepRecord, TaskResult, TaskStatus, ToolResult
from agent.utils import display_text, local_timestamp
from evaluation.evaluator import ResultEvaluator
from execution.module_bus import CapabilityRequest, CognitiveModuleBus
from execution.watchdog import ExecutionWatchdog
from planning.planner import PlanStep, TaskPlan
from planning.task_graph import DynamicTaskGraph, TaskNode
from tools.base import ToolContext
from tools.registry import ToolRegistry


@dataclass(slots=True)
class _NodeOutcome:
    record: StepRecord
    output: str | None
    status: TaskStatus
    error: str | None


class TaskExecutor:
    PARALLEL_SAFE_TOOLS = {"calculator", "datetime", "file_read", "file_search", "system_info", "task_history"}
    NO_RETRY_CODES = {
        "INVALID_ARGUMENT", "PERMISSION_DENIED", "NOT_FOUND", "CONFIRMATION_REQUIRED",
        "TOOL_NOT_AVAILABLE", "INVALID_TOOL_RESULT", "MEDIA_JSON_INVALID", "MEDIA_PLAN_INVALID",
        "MEDIA_PARAMETER_INVALID", "PROMPT_LANGUAGE_ERROR", "MEDIA_SUBJECT_MISMATCH",
        "CODE_PLAN_INVALID", "CODE_PATH_INVALID", "CODE_LANGUAGE_UNSUPPORTED",
        "CODE_GENERATION_INCOMPLETE", "CODE_VALIDATION_FAILED",
        "AUDIO_SYNTHESIS_EMPTY", "AUDIO_SYNTHESIS_INVALID", "MUSIC_GENERATION_UNAVAILABLE", "SONG_LYRICS_EMPTY",
        "NATIVE_VIDEO_UNAVAILABLE", "EXECUTION_ERROR", "RESOURCE_EXHAUSTED",
    }

    def __init__(
        self,
        registry: ToolRegistry,
        max_steps: int = 12,
        max_retries: int = 1,
        timeout_seconds: float = 30.0,
        step_timeout_seconds: float | None = None,
        evaluator: ResultEvaluator | None = None,
        max_parallel_steps: int = 3,
        module_bus: CognitiveModuleBus | None = None,
        max_cycle_repeats: int = 2,
    ) -> None:
        self.registry = registry
        self.max_steps = max_steps
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.step_timeout_seconds = step_timeout_seconds
        self.evaluator = evaluator or ResultEvaluator()
        self.max_parallel_steps = max(1, min(max_parallel_steps, 8))
        self.module_bus = module_bus
        self.max_cycle_repeats = max(2, max_cycle_repeats)

    def execute(
        self,
        plan: TaskPlan,
        context: ToolContext,
        task_id: str,
        user_input: str,
        on_step: Callable[[StepRecord], None] | None = None,
        on_progress: Callable[[ProgressEvent], None] | None = None,
    ) -> TaskResult:
        owned_watchdog = None
        if context.watchdog is None:
            owned_watchdog = ExecutionWatchdog().start()
        context = replace(context, watchdog=context.watchdog or owned_watchdog)

        def tracked(event: ProgressEvent) -> None:
            context.watchdog.heartbeat(event)
            self._emit(on_progress, event)

        try:
            return self._execute_tracked(
                plan, context, task_id, user_input, on_step, tracked,
            )
        finally:
            if owned_watchdog:
                owned_watchdog.stop()

    def _execute_tracked(
        self,
        plan: TaskPlan,
        context: ToolContext,
        task_id: str,
        user_input: str,
        on_step: Callable[[StepRecord], None] | None = None,
        on_progress: Callable[[ProgressEvent], None] | None = None,
    ) -> TaskResult:
        started_monotonic = time.monotonic()
        self._emit(on_progress, ProgressEvent("task_started", "任务图调度开始", 0.0))
        started_at = local_timestamp()
        graph = DynamicTaskGraph.from_plan(plan)
        step_order = {node_id: index for index, node_id in enumerate(graph.nodes)}
        records: list[StepRecord] = []
        outputs: dict[str, str] = {}
        invocation_count = 0
        counter_lock = threading.Lock()
        interrupted: TaskStatus | None = None
        terminal_error: str | None = None

        def reserve_invocation() -> bool:
            nonlocal invocation_count
            with counter_lock:
                if invocation_count >= self.max_steps:
                    return False
                invocation_count += 1
                return True

        while any(node.status == TaskStatus.PENDING for node in graph.nodes.values()):
            interrupted = self._interruption(context, started_monotonic)
            if interrupted:
                terminal_error = "任务已取消" if interrupted == TaskStatus.CANCELLED else "任务执行超时"
                break
            ready = graph.ready_nodes()
            if not ready:
                terminal_error = "任务图存在未满足依赖或依赖环，无法继续调度"
                graph.validate()
                break
            first_parallel = self._is_parallel_safe(ready[0])
            batch = [
                node for node in ready[: self.max_parallel_steps]
                if self._is_parallel_safe(node) == first_parallel
            ] if first_parallel else ready[:1]
            if len(batch) == 1:
                outcomes = [self._execute_node(
                    graph, batch[0], context, outputs, started_monotonic, reserve_invocation, on_progress,
                )]
            else:
                self._emit(on_progress, ProgressEvent(
                    "phase", f"并行执行 {len(batch)} 个独立只读步骤",
                    time.monotonic() - started_monotonic,
                ))
                with ThreadPoolExecutor(max_workers=len(batch), thread_name_prefix="evomind-task") as pool:
                    outcomes = list(pool.map(
                        lambda node: self._execute_node(
                            graph, node, context, outputs, started_monotonic, reserve_invocation, on_progress,
                        ), batch,
                    ))
            recover_after_failure = False
            for node, outcome in zip(batch, outcomes):
                graph.mark(node.node_id, outcome.status, outcome.output if outcome.output is not None else outcome.error)
                records.append(outcome.record)
                if outcome.output is not None:
                    outputs[node.node_id] = outcome.output
                if on_step:
                    on_step(outcome.record)
                if outcome.status != TaskStatus.SUCCESS:
                    terminal_error = outcome.error
                    if outcome.status in {TaskStatus.CANCELLED, TaskStatus.TIMEOUT}:
                        interrupted = outcome.status
                    if any(attempt.code == "LOOP_DETECTED" for attempt in outcome.record.attempts):
                        recover_after_failure = True
                        interrupted = None
                    elif outcome.status == TaskStatus.TIMEOUT and context.watchdog.stalled:
                        recover_after_failure = True
                        interrupted = None
            if recover_after_failure:
                for failed_node in batch:
                    if failed_node.status != TaskStatus.SUCCESS:
                        for skipped in graph.skip_descendants(failed_node.node_id):
                            record = StepRecord(
                                skipped.node_id, skipped.decision.tool_name, dict(skipped.decision.arguments),
                                status=TaskStatus.SKIPPED, started_at=local_timestamp(), finished_at=local_timestamp(),
                                error=str(skipped.result), duration_seconds=0.0,
                            )
                            records.append(record)
                            if on_step:
                                on_step(record)
                context.watchdog.recover()
                terminal_error = terminal_error or "异常步骤已终止，独立后续步骤继续执行"
                continue
            if terminal_error:
                break

        records.sort(key=lambda record: step_order.get(record.step_id, len(step_order)))
        status, evaluation_error = self.evaluator.evaluate(records, interrupted)
        output_parts = [f"{step_id}：{output}" for step_id, output in outputs.items()]
        output = next(iter(outputs.values())) if len(outputs) == 1 else "\n".join(output_parts)
        error = terminal_error or evaluation_error
        if status != TaskStatus.SUCCESS and error and error not in output:
            output = f"{output}\n错误：{error}".strip()
        result = TaskResult(
            task_id=task_id, user_input=user_input, status=status, output=output,
            steps=records, started_at=started_at, finished_at=local_timestamp(), error=error,
        )
        result.metadata["duration_seconds"] = time.monotonic() - started_monotonic
        result.metadata["task_graph"] = graph.to_dict()
        result.metadata["watchdog"] = context.watchdog.status()
        if any(node.status == TaskStatus.SKIPPED for node in graph.nodes.values()):
            result.metadata["continued_after_loop"] = True
        self._emit(on_progress, ProgressEvent(
            "task_finished", f"任务执行结束：{status.value}",
            time.monotonic() - started_monotonic, status=status.value,
        ))
        return result

    def _execute_node(
        self,
        graph: DynamicTaskGraph,
        node: TaskNode,
        context: ToolContext,
        outputs: dict[str, str],
        task_started: float,
        reserve_invocation: Callable[[], bool],
        on_progress: Callable[[ProgressEvent], None] | None,
    ) -> _NodeOutcome:
        graph.start(node.node_id)
        step = node.to_plan_step()
        step_started = time.monotonic()
        record = StepRecord(step.step_id, step.decision.tool_name, dict(step.decision.arguments))
        record.started_at = local_timestamp()
        record.status = TaskStatus.RUNNING
        output: str | None = None
        status = TaskStatus.FAILED
        error: str | None = None
        self._emit(on_progress, ProgressEvent(
            "step_started", f"步骤 {step.step_id}：{step.decision.tool_name or 'response'}",
            time.monotonic() - task_started, step.step_id, tool_name=step.decision.tool_name,
        ))
        try:
            if self._interruption(context, task_started, step_started):
                status = self._interruption(context, task_started, step_started) or TaskStatus.TIMEOUT
                error = "任务已取消" if status == TaskStatus.CANCELLED else "任务或步骤执行超时"
            elif step.decision.kind == "response":
                output = step.decision.response or ""
                status = TaskStatus.SUCCESS if step.decision.supported else TaskStatus.FAILED
                if not step.decision.supported:
                    error = output
                    output = None
            else:
                record.arguments = self._resolve_arguments(step, outputs)
                failure_signatures: dict[str, int] = {}
                for attempt in range(self.max_retries + 1):
                    interrupted = self._interruption(context, task_started, step_started)
                    if interrupted:
                        status, error = interrupted, "任务已取消" if interrupted == TaskStatus.CANCELLED else "任务或步骤执行超时"
                        break
                    if not reserve_invocation():
                        error = f"已达到最大工具执行步数 {self.max_steps}"
                        break
                    try:
                        self._emit(on_progress, ProgressEvent(
                            "tool_started", f"调用工具 {step.decision.tool_name}（第 {attempt + 1} 次）",
                            time.monotonic() - task_started, step.step_id, tool_name=step.decision.tool_name,
                        ))
                        tool_name = step.decision.tool_name or ""
                        if self.module_bus is None:
                            self.registry.get(tool_name)
                        deadline = self._step_deadline(context, task_started, step_started)
                        step_context = replace(
                            context, metadata={**context.metadata, "task_step_id": step.step_id},
                            deadline=deadline,
                            progress=lambda message: self._emit(on_progress, ProgressEvent(
                                "tool_progress", message, time.monotonic() - task_started,
                                step.step_id, tool_name=step.decision.tool_name,
                            )),
                        )
                        if self.module_bus is not None:
                            result = self.module_bus.request(CapabilityRequest(
                                capability=tool_name, preferred_module=tool_name,
                                payload={"arguments": record.arguments, "context": step_context},
                                task_id=context.metadata.get("task_id"), reason="动态任务图工具执行",
                            ))
                        else:
                            result = self.registry.get(tool_name).run(record.arguments, step_context)
                    except LookupError as exc:
                        result = ToolResult.fail(f"工具不存在或已禁用：{exc}", "TOOL_NOT_AVAILABLE")
                    except Exception as exc:
                        result = ToolResult.fail(str(exc), "TOOL_NOT_AVAILABLE")
                    if not isinstance(result, ToolResult):
                        result = ToolResult.fail("工具必须返回 ToolResult", "INVALID_TOOL_RESULT")
                    record.attempts.append(result)
                    boundary_interruption = self._interruption(context, task_started, step_started)
                    if boundary_interruption:
                        status = boundary_interruption
                        error = "任务已取消" if status == TaskStatus.CANCELLED else "任务或步骤执行超时"
                        break
                    self._emit(on_progress, ProgressEvent(
                        "tool_finished", f"工具返回：{result.code}",
                        time.monotonic() - task_started, step.step_id,
                        status="success" if result.success else "failed", tool_name=step.decision.tool_name,
                        detail=result.error or "",
                    ))
                    if result.success:
                        status = TaskStatus.SUCCESS
                        output = display_text(result.data)
                        error = None
                        break
                    error = result.error
                    status = TaskStatus.FAILED
                    if result.code in {"OPERATION_CANCELLED", "TIMEOUT"}:
                        status = TaskStatus.CANCELLED if result.code == "OPERATION_CANCELLED" else TaskStatus.TIMEOUT
                        break
                    if result.code in self.NO_RETRY_CODES:
                        status = TaskStatus.FAILED
                        break
                    signature = f"{step.decision.tool_name}:{result.code}:{json.dumps(record.arguments, ensure_ascii=False, sort_keys=True, default=str)}"
                    failure_signatures[signature] = failure_signatures.get(signature, 0) + 1
                    if failure_signatures[signature] >= self.max_cycle_repeats:
                        loop_result = ToolResult.fail(
                            f"检测到重复失败循环；已终止该步骤。直接原因：{result.error}",
                            "LOOP_DETECTED", cause=result.error, cause_code=result.code,
                        )
                        record.attempts.append(loop_result)
                        error = loop_result.error
                        status = TaskStatus.FAILED
                        break
                    if attempt < self.max_retries and not self._interruption(context, task_started, step_started):
                        time.sleep(0)
                    else:
                        break
        except Exception as exc:
            error = str(exc)
            status = TaskStatus.FAILED
        record.status = status
        record.error = error
        record.finished_at = local_timestamp()
        record.duration_seconds = time.monotonic() - step_started
        self._emit(on_progress, ProgressEvent(
            "step_finished", f"步骤 {step.step_id} 完成：{status.value}",
            time.monotonic() - task_started, step.step_id,
            status=status.value, tool_name=step.decision.tool_name, detail=error or "",
        ))
        return _NodeOutcome(record, output, status, error)

    def _step_deadline(self, context: ToolContext, task_started: float, step_started: float) -> float | None:
        deadlines = [context.deadline] if context.deadline is not None else []
        if self.timeout_seconds > 0:
            deadlines.append(task_started + self.timeout_seconds)
        if self.step_timeout_seconds is not None and self.step_timeout_seconds > 0:
            deadlines.append(step_started + self.step_timeout_seconds)
        return min(deadlines) if deadlines else None

    def _is_parallel_safe(self, node: TaskNode) -> bool:
        if node.decision.kind == "response":
            return node.decision.supported
        tool = node.decision.tool_name or ""
        if tool in self.PARALLEL_SAFE_TOOLS:
            return True
        if tool == "knowledge":
            return node.decision.arguments.get("action") == "search"
        if tool == "memory":
            return node.decision.arguments.get("action") == "search"
        return False

    def _interruption(self, context: ToolContext, started: float, step_started: float | None = None) -> TaskStatus | None:
        if context.cancellation.is_set():
            return TaskStatus.CANCELLED
        if context.watchdog and context.watchdog.stalled:
            return TaskStatus.TIMEOUT
        if self.timeout_seconds > 0 and time.monotonic() - started >= self.timeout_seconds:
            return TaskStatus.TIMEOUT
        if (
            self.step_timeout_seconds is not None and step_started is not None
            and self.step_timeout_seconds > 0
            and time.monotonic() - step_started >= self.step_timeout_seconds
        ):
            return TaskStatus.TIMEOUT
        return None

    @staticmethod
    def _emit(callback: Callable[[ProgressEvent], None] | None, event: ProgressEvent) -> None:
        if callback:
            callback(event)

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
