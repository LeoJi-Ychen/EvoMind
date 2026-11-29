from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.types import TaskStatus
from decision.decision import Decision
from planning.planner import PlanStep, TaskPlan


@dataclass(slots=True)
class TaskNode:
    node_id: str
    goal: str
    decision: Decision
    depends_on: list[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    attempts: int = 0
    revisions: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_plan_step(self) -> PlanStep:
        return PlanStep(self.node_id, self.decision, list(self.depends_on))


class DynamicTaskGraph:
    ACTIVE_STATES = {TaskStatus.PENDING, TaskStatus.RUNNING, TaskStatus.SUSPENDED}

    def __init__(self) -> None:
        self.nodes: dict[str, TaskNode] = {}

    def add(self, node: TaskNode) -> TaskNode:
        if node.node_id in self.nodes:
            raise ValueError(f"重复任务节点：{node.node_id}")
        if len(set(node.depends_on)) != len(node.depends_on) or node.node_id in node.depends_on:
            raise ValueError(f"任务依赖重复或引用自身：{node.node_id}")
        self.nodes[node.node_id] = node
        try:
            self._check_cycles()
        except Exception:
            del self.nodes[node.node_id]
            raise
        return node

    def extend(self, nodes: list[TaskNode]) -> None:
        for node in nodes:
            self.add(node)
        self.validate()

    def ready_nodes(self) -> list[TaskNode]:
        return [
            node for node in self.nodes.values()
            if node.status == TaskStatus.PENDING
            and all(
                dependency in self.nodes and self.nodes[dependency].status == TaskStatus.SUCCESS
                for dependency in node.depends_on
            )
        ]

    def blocked_nodes(self) -> dict[str, list[str]]:
        return {
            node.node_id: [
                dependency for dependency in node.depends_on
                if dependency not in self.nodes or self.nodes[dependency].status != TaskStatus.SUCCESS
            ]
            for node in self.nodes.values() if node.status == TaskStatus.PENDING
        }

    def has_deadlock(self) -> bool:
        return bool(self.blocked_nodes()) and not self.ready_nodes() and not any(
            node.status in {TaskStatus.RUNNING, TaskStatus.SUSPENDED} for node in self.nodes.values()
        )

    def start(self, node_id: str) -> TaskNode:
        node = self.nodes[node_id]
        if node not in self.ready_nodes():
            raise ValueError(f"节点尚不可执行：{node_id}")
        node.status = TaskStatus.RUNNING
        node.attempts += 1
        return node

    def mark(self, node_id: str, status: TaskStatus, result: Any = None) -> None:
        node = self.nodes[node_id]
        if node.status != TaskStatus.RUNNING:
            raise ValueError(f"只有运行中节点才能结束：{node_id}")
        if status not in {TaskStatus.SUCCESS, TaskStatus.FAILED, TaskStatus.CANCELLED, TaskStatus.TIMEOUT}:
            raise ValueError(f"无效节点结束状态：{status}")
        node.status = status
        node.result = result

    def complete(self, node_id: str, result: Any) -> None:
        self.mark(node_id, TaskStatus.SUCCESS, result)

    def fail(self, node_id: str, error: Any) -> None:
        self.mark(node_id, TaskStatus.FAILED, error)

    def suspend(self, node_id: str) -> None:
        node = self.nodes[node_id]
        if node.status not in {TaskStatus.PENDING, TaskStatus.RUNNING}:
            raise ValueError("只有等待或运行中的节点可以挂起")
        node.status = TaskStatus.SUSPENDED

    def resume(self, node_id: str) -> TaskNode:
        node = self.nodes[node_id]
        if node.status != TaskStatus.SUSPENDED:
            raise ValueError("只有挂起节点才能恢复")
        if any(self.nodes[dep].status == TaskStatus.FAILED for dep in node.depends_on if dep in self.nodes):
            raise ValueError("前置节点失败，不能直接恢复")
        node.status = TaskStatus.PENDING
        return node

    def retry(self, node_id: str, max_revisions: int = 1) -> TaskNode:
        node = self.nodes[node_id]
        if node.status != TaskStatus.FAILED:
            raise ValueError("只有失败节点可以重试")
        if node.revisions >= max_revisions:
            raise ValueError("节点已达到修订次数上限")
        node.revisions += 1
        node.status = TaskStatus.PENDING
        return node

    def skip_descendants(self, node_id: str) -> list[TaskNode]:
        blocked = {node_id}
        skipped: list[TaskNode] = []
        changed = True
        while changed:
            changed = False
            for node in self.nodes.values():
                if node.status != TaskStatus.PENDING:
                    continue
                if any(dependency in blocked for dependency in node.depends_on):
                    node.status = TaskStatus.SKIPPED
                    node.result = "前置步骤未成功，当前步骤已跳过"
                    blocked.add(node.node_id)
                    skipped.append(node)
                    changed = True
        return skipped

    def topological_order(self) -> list[TaskNode]:
        ordered: list[TaskNode] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in visiting:
                raise ValueError(f"检测到依赖环：{node_id}")
            if node_id in visited:
                return
            visiting.add(node_id)
            for dependency in self.nodes[node_id].depends_on:
                if dependency in self.nodes:
                    visit(dependency)
            visiting.remove(node_id)
            visited.add(node_id)
            ordered.append(self.nodes[node_id])

        for node_id in self.nodes:
            visit(node_id)
        return ordered

    def validate(self) -> None:
        missing = {
            dependency for node in self.nodes.values() for dependency in node.depends_on
            if dependency not in self.nodes
        }
        if missing:
            raise ValueError(f"依赖节点不存在：{sorted(missing)}")
        self._check_cycles()

    def to_plan(self) -> TaskPlan:
        self.validate()
        return TaskPlan([node.to_plan_step() for node in self.topological_order()], {"planner": "dynamic_task_graph"})

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [{
                "node_id": node.node_id, "goal": node.goal, "depends_on": node.depends_on,
                "status": node.status.value, "attempts": node.attempts, "revisions": node.revisions,
                "metadata": node.metadata,
            } for node in self.nodes.values()],
            "deadlocked": self.has_deadlock(),
        }

    def _check_cycles(self) -> None:
        self.topological_order()

    @classmethod
    def from_plan(cls, plan: TaskPlan) -> DynamicTaskGraph:
        graph = cls()
        graph.extend([
            TaskNode(step.step_id, step.decision.tool_name or "response", step.decision, list(step.depends_on))
            for step in plan.steps
        ])
        return graph
