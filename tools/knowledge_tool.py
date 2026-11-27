from __future__ import annotations

from agent.types import ToolResult
from knowledge.store import KnowledgeStore
from tools.base import BaseTool, ToolContext
from tools.security import PathPolicy


class KnowledgeTool(BaseTool):
    name = "knowledge"
    description = "本地知识的新增、修改、删除、导入及关键词检索"

    def __init__(self, store: KnowledgeStore, policy: PathPolicy, confirm_destructive: bool = True) -> None:
        super().__init__()
        self.store = store
        self.policy = policy
        self.confirm_destructive = confirm_destructive

    def validate(self, arguments: dict) -> None:
        super().validate(arguments)
        if arguments.get("action", "search") not in {"search", "add", "update", "delete", "import", "invalid_add", "invalid_update"}:
            raise ValueError("不支持的知识操作")

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        action = arguments.get("action", "search")
        if action in {"invalid_add", "invalid_update"}:
            return ToolResult.fail("知识格式无效；添加：标题 | 内容 | 标签；修改：ID | 标题 | 内容 | 标签", "INVALID_ARGUMENT")
        if action == "add":
            item = self.store.add(arguments.get("title", ""), arguments.get("content", ""), arguments.get("tags", ""))
            return ToolResult.ok({"item": item, "formatted": f"已添加知识 {item['id']}：{item['title']}"})
        if action == "update":
            item = self.store.update(int(arguments["id"]), arguments.get("title", ""), arguments.get("content", ""), arguments.get("tags", ""))
            return ToolResult.ok({"item": item, "formatted": f"已修改知识 {item['id']}：{item['title']}"})
        if action == "delete":
            item_id = int(arguments["id"])
            if self.confirm_destructive and not context.request_confirmation(f"确认删除知识 {item_id}？"):
                return ToolResult.fail("用户未确认删除，操作已取消", "OPERATION_CANCELLED")
            self.store.delete(item_id)
            return ToolResult.ok({"id": item_id, "formatted": f"已删除知识 {item_id}"})
        if action == "import":
            path = self.policy.resolve(self.required_string(arguments, "path"), must_exist=True)
            result = self.store.import_file(path)
            result["formatted"] = f"已导入 {result['imported']} 条知识，来源：{result['source']}"
            return ToolResult.ok(result)
        items = self.store.search(self.required_string(arguments, "query"), int(arguments.get("limit", 10)))
        if not items:
            return ToolResult.ok({"items": [], "count": 0, "formatted": f"本地知识库中未找到“{arguments['query']}”相关内容"})
        lines = []
        for item in items:
            lines.append(
                f"[{item['id']}] {item['title']}\n{item['content']}\n"
                f"标签：{item.get('tags') or '无'}；来源：{item.get('source', '未知')}"
            )
        return ToolResult.ok({"items": items, "count": len(items), "formatted": "\n\n".join(lines)})
