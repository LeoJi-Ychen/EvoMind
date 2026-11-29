from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any


class SpecialistModelHub:
    def __init__(self, unload_main: Callable[[], bool], reload_main: Callable[[], None]) -> None:
        self.unload_main = unload_main
        self.reload_main = reload_main
        self.active_model: Any = None
        self.active_name: str | None = None
        self.reused_active_calls = 0
        self.model_load_calls = 0

    def run(self, name: str, loader: Callable[[], Any], operation: Callable[[Any], Any]) -> Any:
        if self.active_name == name and self.active_model is not None:
            self.reused_active_calls += 1
            return operation(self.active_model)
        if self.active_name is not None:
            raise RuntimeError(f"专业模型 {self.active_name} 正在运行，不能并发加载 {name}")
        should_reload = self.unload_main()
        model = None
        try:
            model = loader()
            self.model_load_calls += 1
            self.active_model = model
            self.active_name = name
            return operation(model)
        finally:
            if model is not None and hasattr(model, "unload"):
                model.unload()
            self.active_model = None
            self.active_name = None
            model = None
            operation = None
            loader = None
            self._release_accelerator_cache()
            if should_reload:
                self.reload_main()

    @staticmethod
    def _release_accelerator_cache() -> None:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def status(self) -> dict[str, Any]:
        return {
            "active_specialist": self.active_name,
            "reused_active_calls": self.reused_active_calls,
            "model_load_calls": self.model_load_calls,
            "scheduling": "lazy_single_specialist_with_configured_main_model_restore",
        }
