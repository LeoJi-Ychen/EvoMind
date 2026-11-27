from __future__ import annotations

import fnmatch
import os
from pathlib import Path

from agent.types import ToolResult
from tools.base import BaseTool, ToolContext
from tools.security import PathPolicy


class FileReadTool(BaseTool):
    name = "file_read"
    description = "读取白名单目录内的文本文件"

    def __init__(self, policy: PathPolicy, max_bytes: int = 1_048_576) -> None:
        super().__init__()
        self.policy = policy
        self.max_bytes = max_bytes

    def validate(self, arguments: dict) -> None:
        super().validate(arguments)
        self.required_string(arguments, "path")

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        path = self.policy.resolve(arguments["path"], must_exist=True)
        if not path.is_file():
            raise ValueError(f"不是普通文件：{path.name}")
        size = path.stat().st_size
        if size > self.max_bytes:
            raise ValueError(f"文件超过读取上限 {self.max_bytes} 字节")
        content = path.read_text(encoding="utf-8-sig")
        return ToolResult.ok({
            "path": str(path), "content": content, "size": size,
            "formatted": content if content else "（文件为空）",
        })


class FileWriteTool(BaseTool):
    name = "file_write"
    description = "在白名单目录内创建或经确认覆盖文本文件"

    def __init__(self, policy: PathPolicy, max_bytes: int = 1_048_576, confirm_overwrite: bool = True) -> None:
        super().__init__()
        self.policy = policy
        self.max_bytes = max_bytes
        self.confirm_overwrite = confirm_overwrite

    def validate(self, arguments: dict) -> None:
        super().validate(arguments)
        self.required_string(arguments, "path")
        if not isinstance(arguments.get("content"), str):
            raise ValueError("参数 content 必须是字符串")

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        path = self.policy.resolve(arguments["path"])
        content = arguments["content"]
        size = len(content.encode("utf-8"))
        if size > self.max_bytes:
            raise ValueError(f"内容超过写入上限 {self.max_bytes} 字节")
        exists = path.exists()
        if exists and not path.is_file():
            raise ValueError("目标路径不是普通文件")
        if exists and not arguments.get("overwrite", False):
            return ToolResult.fail("文件已存在；请使用“覆盖写入文件”并确认", "CONFIRMATION_REQUIRED")
        if exists and self.confirm_overwrite and not context.request_confirmation(f"确认覆盖文件 {path.name}？"):
            return ToolResult.fail("用户未确认覆盖，操作已取消", "OPERATION_CANCELLED")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        action = "覆盖" if exists else "创建"
        return ToolResult.ok({"path": str(path), "bytes": size, "formatted": f"已{action}文件：{path.name}"})


class FileSearchTool(BaseTool):
    name = "file_search"
    description = "在白名单目录中搜索文件，不跟随目录符号链接"

    def __init__(self, policy: PathPolicy) -> None:
        super().__init__()
        self.policy = policy

    def validate(self, arguments: dict) -> None:
        super().validate(arguments)
        pattern = self.required_string(arguments, "pattern")
        if len(pattern) > 255 or "\x00" in pattern:
            raise ValueError("文件搜索模式无效")

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        pattern = arguments["pattern"].strip()
        matches: list[str] = []
        for root in self.policy.allowed:
            if not root.exists():
                continue
            for directory, dirnames, filenames in os.walk(root, followlinks=False):
                dirnames[:] = [name for name in dirnames if not (Path(directory) / name).is_symlink()]
                for filename in filenames:
                    path = Path(directory) / filename
                    relative = path.relative_to(root).as_posix()
                    if fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(filename, pattern):
                        try:
                            resolved = self.policy.resolve(path, must_exist=True)
                        except PermissionError:
                            continue
                        matches.append(str(resolved))
                        if len(matches) >= 200:
                            break
                if len(matches) >= 200:
                    break
        return ToolResult.ok({
            "items": sorted(matches), "count": len(matches),
            "formatted": "\n".join(sorted(matches)) if matches else "未找到匹配文件",
        })
