from __future__ import annotations

import os
import platform
import sys
from datetime import datetime

from agent.types import ToolResult
from tools.base import BaseTool, ToolContext


class DateTimeTool(BaseTool):
    name = "datetime"
    description = "读取本地日期、时间和时区"

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        now = datetime.now().astimezone()
        data = {
            "iso": now.isoformat(timespec="seconds"),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "timezone": str(now.tzinfo),
        }
        data["formatted"] = f"本地时间：{data['iso']}（{data['timezone']}）"
        return ToolResult.ok(data)


class SystemInfoTool(BaseTool):
    name = "system_info"
    description = "查看离线的基础系统与 Python 信息"

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        data = {
            "system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
        }
        data["formatted"] = (
            f"系统：{data['system']} {data['release']}；架构：{data['machine']}；"
            f"Python：{data['python']}；逻辑 CPU：{data['cpu_count']}"
        )
        return ToolResult.ok(data)
