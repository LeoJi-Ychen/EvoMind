from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(slots=True)
class CapabilityRequest:
    capability: str
    payload: dict[str, Any]
    preferred_module: str | None = None
    max_resource_cost: float | None = None
    task_id: str | None = None
    reason: str = ""
    timeout_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CognitiveModule:
    name: str
    capabilities: list[str]
    handler: Callable[[dict[str, Any]], Any]
    version: str = "1.0"
    resource_cost: float = 1.0
    success_rate: float = 0.5
    enabled: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    calls: int = 0
    failures: int = 0
    total_duration_seconds: float = 0.0


class CognitiveModuleBus:
    def __init__(self) -> None:
        self.modules: dict[str, CognitiveModule] = {}
        self._lock = threading.RLock()

    def register(self, module: CognitiveModule, replace: bool = False) -> None:
        with self._lock:
            if module.name in self.modules and not replace:
                raise ValueError(f"模块已注册：{module.name}")
            if not module.name or not module.capabilities or module.resource_cost < 0:
                raise ValueError("模块名称、能力和非负资源成本不能为空")
            self.modules[module.name] = module

    def unregister(self, name: str) -> None:
        with self._lock:
            self.modules.pop(name, None)

    def request(self, request: CapabilityRequest) -> Any:
        with self._lock:
            candidates = [
                module for module in self.modules.values()
                if module.enabled and request.capability in module.capabilities
                and (request.preferred_module is None or module.name == request.preferred_module)
                and (request.max_resource_cost is None or module.resource_cost <= request.max_resource_cost)
            ]
            if not candidates:
                raise LookupError(f"没有可处理该能力请求的已启用模块：{request.capability}")
            module = min(candidates, key=lambda item: (item.resource_cost, -item.success_rate))
        started = time.monotonic()
        try:
            result = module.handler(request.payload)
            if request.timeout_seconds is not None and time.monotonic() - started > request.timeout_seconds:
                raise TimeoutError(f"模块 {module.name} 超过能力请求预算")
            success = bool(getattr(result, "success", True))
            if not success:
                raise ModuleExecutionFailed(str(getattr(result, "error", "模块执行失败")), result)
            self._record(module, True, time.monotonic() - started)
            return result
        except ModuleExecutionFailed as exc:
            self._record(module, False, time.monotonic() - started)
            return exc.result
        except Exception:
            self._record(module, False, time.monotonic() - started)
            raise

    def suspend(self, name: str) -> None:
        self.modules[name].enabled = False

    def resume(self, name: str) -> None:
        self.modules[name].enabled = True

    def status(self) -> dict[str, Any]:
        return {
            name: {
                "capabilities": module.capabilities, "version": module.version,
                "enabled": module.enabled, "resource_cost": module.resource_cost,
                "success_rate": round(module.success_rate, 4), "calls": module.calls,
                "failures": module.failures, "total_duration_seconds": round(module.total_duration_seconds, 3),
                "metadata": module.metadata,
            }
            for name, module in self.modules.items()
        }

    def _record(self, module: CognitiveModule, success: bool, duration: float) -> None:
        with self._lock:
            module.calls += 1
            module.failures += int(not success)
            module.total_duration_seconds += duration
            module.success_rate = module.success_rate * 0.9 + (0.1 if success else 0.0)


class ModuleExecutionFailed(RuntimeError):
    def __init__(self, message: str, result: Any) -> None:
        super().__init__(message)
        self.result = result
