from __future__ import annotations

from agent.types import ToolResult
from learning.experience import ExperienceStore
from tools.base import BaseTool, ToolContext


class TaskHistoryTool(BaseTool):
    name = "task_history"
    description = "查询本地任务执行历史"

    def __init__(self, store: ExperienceStore) -> None:
        super().__init__()
        self.store = store

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        if arguments.get("task_id"):
            task = self.store.get_task(str(arguments["task_id"]))
            return ToolResult.ok({"task": task, "formatted": str(task)})
        items = self.store.history(int(arguments.get("limit", 10)), arguments.get("status"))
        lines = [
            f"{item['created_at']} [{item['status']}] {item['task_id']}：{item['user_input']} -> {item['output']}"
            for item in items
        ]
        return ToolResult.ok({
            "items": items, "count": len(items),
            "formatted": "\n".join(lines) if lines else "暂无历史任务",
        })
