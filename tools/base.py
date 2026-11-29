from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.error import HTTPError, URLError

from agent.types import ToolResult
from multimodal.errors import MediaGenerationError


class OperationCancelled(RuntimeError):
    pass


class ToolDeadlineExceeded(TimeoutError):
    pass


@dataclass(slots=True)
class ToolContext:
    confirm: Callable[[str], bool] | None = None
    cancellation: threading.Event = field(default_factory=threading.Event)
    metadata: dict[str, Any] = field(default_factory=dict)
    deadline: float | None = None
    progress: Callable[[str], None] | None = None
    watchdog: Any = None

    def request_confirmation(self, message: str) -> bool:
        return bool(self.confirm and self.confirm(message))

    def check_active(self) -> None:
        if self.cancellation.is_set():
            raise OperationCancelled("任务已由用户取消")
        if self.watchdog and self.watchdog.stalled:
            raise ToolDeadlineExceeded(f"无进展看门狗已终止当前阶段：{self.watchdog.reason}")
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise ToolDeadlineExceeded("任务或当前步骤已达到时间预算")

    def notify(self, message: str) -> None:
        if self.progress:
            self.progress(message)


class BaseTool(ABC):
    name = "base"
    description = "工具接口"

    def __init__(self) -> None:
        self.logger = logging.getLogger(f"local_ai.tools.{self.name}")
        self.logger.addHandler(logging.NullHandler())

    def run(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        try:
            self.validate(arguments)
            context.check_active()
            result = self.execute(arguments, context)
            if not isinstance(result, ToolResult):
                raise TypeError("工具必须返回 ToolResult")
            return result
        except OperationCancelled as exc:
            return ToolResult.fail(str(exc), "OPERATION_CANCELLED")
        except ToolDeadlineExceeded as exc:
            return ToolResult.fail(str(exc), "TIMEOUT")
        except MediaGenerationError as exc:
            return ToolResult.fail(str(exc), exc.code, stage=exc.stage, **exc.details)
        except PermissionError as exc:
            return ToolResult.fail(str(exc), "PERMISSION_DENIED")
        except FileNotFoundError as exc:
            return ToolResult.fail(str(exc), "NOT_FOUND")
        except MemoryError:
            self.logger.exception("工具 %s 本地内存不足", self.name)
            return ToolResult.fail("本地内存不足，已停止当前操作；请关闭其他重模型进程后重试", "RESOURCE_EXHAUSTED")
        except (ValueError, KeyError, TypeError) as exc:
            return ToolResult.fail(str(exc), "INVALID_ARGUMENT")
        except HTTPError as exc:
            return ToolResult.fail(f"HTTP {exc.code}: {exc.reason}", "HTTP_ERROR")
        except (URLError, TimeoutError, ConnectionError) as exc:
            code = "NETWORK_ERROR" if self.name.startswith("web_") else "EXECUTION_ERROR"
            label = "网络连接不可用" if code == "NETWORK_ERROR" else "本地模型或执行服务连接失败"
            return ToolResult.fail(f"{label}：{exc}", code)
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
