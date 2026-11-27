from __future__ import annotations

from collections.abc import Callable
from typing import Any


class SpecialistModelHub:
    def __init__(self, unload_main: Callable[[], bool], reload_main: Callable[[], None]) -> None:
        self.unload_main = unload_main
        self.reload_main = reload_main
        self.active_model: Any = None
        self.active_name: str | None = None

    def run(self, name: str, loader: Callable[[], Any], operation: Callable[[Any], Any]) -> Any:
        if self.active_name is not None:
            raise RuntimeError(f"专业模型 {self.active_name} 正在运行，不能并发加载 {name}")
        should_reload = self.unload_main()
        model = None
        try:
            model = loader()
            self.active_model = model
            self.active_name = name
            return operation(model)
        finally:
            if model is not None and hasattr(model, "unload"):
                model.unload()
            self.active_model = None
            self.active_name = None
            if should_reload:
                self.reload_main()

    def status(self) -> dict[str, Any]:
        return {
            "active_specialist": self.active_name,
            "scheduling": "lazy_single_specialist_with_main_model_reload",
        }
