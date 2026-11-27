from __future__ import annotations

import json

from agent.types import ToolResult
from memory.long_term import LongTermMemory
from tools.base import BaseTool, ToolContext
from tools.security import PathPolicy


class MemoryTool(BaseTool):
    name = "memory"
    description = "新增、查询、修改、删除、清空及导入导出长期记忆"

    def __init__(self, store: LongTermMemory, policy: PathPolicy, confirm_destructive: bool = True, confirm_overwrite: bool = True) -> None:
        super().__init__()
        self.store = store
        self.policy = policy
        self.confirm_destructive = confirm_destructive
        self.confirm_overwrite = confirm_overwrite

    def validate(self, arguments: dict) -> None:
        super().validate(arguments)
        action = arguments.get("action", "search")
        if action not in {"add", "search", "update", "delete", "clear", "import", "export"}:
            raise ValueError(f"不支持的记忆操作：{action}")

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        action = arguments.get("action", "search")
        if action == "add":
            item = self.store.add(arguments.get("content", ""), arguments.get("category", "user"))
            return ToolResult.ok({"item": item, "formatted": f"已记住（ID {item['id']}）：{item['content']}"})
        if action == "search":
            items = self.store.search(
                query=arguments.get("query", ""), category=arguments.get("category"),
                start_time=arguments.get("start_time"), end_time=arguments.get("end_time"),
                limit=arguments.get("limit", 50),
            )
            formatted = self._format_items(items) if items else "未找到匹配的长期记忆"
            return ToolResult.ok({"items": items, "count": len(items), "formatted": formatted})
        if action == "update":
            item = self.store.update(int(arguments["id"]), arguments.get("content", ""), arguments.get("category"))
            return ToolResult.ok({"item": item, "formatted": f"已修改记忆 {item['id']}：{item['content']}"})
        if action == "delete":
            item_id = int(arguments["id"])
            if self.confirm_destructive and not context.request_confirmation(f"确认删除记忆 {item_id}？"):
                return ToolResult.fail("用户未确认删除，操作已取消", "OPERATION_CANCELLED")
            self.store.delete(item_id)
            return ToolResult.ok({"id": item_id, "formatted": f"已删除记忆 {item_id}"})
        if action == "clear":
            if self.confirm_destructive and not context.request_confirmation("确认清空全部长期记忆？此操作不可撤销"):
                return ToolResult.fail("用户未确认清空，操作已取消", "OPERATION_CANCELLED")
            count = self.store.clear()
            return ToolResult.ok({"count": count, "formatted": f"已清空 {count} 条长期记忆"})
        path = self.policy.resolve(self.required_string(arguments, "path"), must_exist=action == "import")
        if action == "import":
            result = self.store.import_data(path)
            result["formatted"] = f"记忆导入完成：新增 {result['imported']} 条，跳过 {result['skipped']} 条"
            return ToolResult.ok(result)
        if path.exists() and self.confirm_overwrite and not context.request_confirmation(f"确认覆盖导出文件 {path.name}？"):
            return ToolResult.fail("用户未确认覆盖，操作已取消", "OPERATION_CANCELLED")
        count = self.store.export_data(path)
        return ToolResult.ok({"count": count, "path": str(path), "formatted": f"已导出 {count} 条记忆到 {path.name}"})

    @staticmethod
    def _format_items(items: list[dict]) -> str:
        return "\n".join(
            f"[{item['id']}] ({item['category']}) {item['content']} — {item['updated_at']}"
            for item in items
        )
