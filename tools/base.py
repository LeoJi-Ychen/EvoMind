from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.error import HTTPError, URLError

from agent.types import ToolResult


@dataclass(slots=True)
class ToolContext:
    confirm: Callable[[str], bool] | None = None
    cancellation: threading.Event = field(default_factory=threading.Event)
    metadata: dict[str, Any] = field(default_factory=dict)

    def request_confirmation(self, message: str) -> bool:
        return bool(self.confirm and self.confirm(message))


class BaseTool(ABC):
    name = "base"
    description = "工具接口"

    def __init__(self) -> None:
        self.logger = logging.getLogger(f"local_ai.tools.{self.name}")
        self.logger.addHandler(logging.NullHandler())

    def run(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        try:
            self.validate(arguments)
            result = self.execute(arguments, context)
            if not isinstance(result, ToolResult):
                raise TypeError("工具必须返回 ToolResult")
            return result
        except PermissionError as exc:
            return ToolResult.fail(str(exc), "PERMISSION_DENIED")
        except FileNotFoundError as exc:
            return ToolResult.fail(str(exc), "NOT_FOUND")
        except (ValueError, KeyError, TypeError) as exc:
            return ToolResult.fail(str(exc), "INVALID_ARGUMENT")
        except HTTPError as exc:
            return ToolResult.fail(f"HTTP {exc.code}: {exc.reason}", "HTTP_ERROR")
        except (URLError, TimeoutError, ConnectionError) as exc:
            code = "NETWORK_ERROR" if self.name.startswith("web_") else "EXECUTION_ERROR"
            return ToolResult.fail(f"网络连接不可用：{exc}", code)
        except Exception as exc:
            self.logger.exception("工具 %s 执行异常", self.name)
            return ToolResult.fail(f"{type(exc).__name__}: {exc}", "EXECUTION_ERROR")

    def validate(self, arguments: dict[str, Any]) -> None:
        if not isinstance(arguments, dict):
            raise TypeError("工具参数必须是字典")

    @abstractmethod
    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        pass

    @staticmethod
    def required_string(arguments: dict[str, Any], key: str) -> str:
        value = arguments.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"缺少有效参数：{key}")
        return value.strip()
