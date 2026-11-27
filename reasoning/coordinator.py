from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor

from reasoning.base import Insight, ReasoningContext, Thought, ThoughtModule


class ReasoningCoordinator:
    def __init__(
        self,
        modules: list[ThoughtModule],
        max_workers: int = 5,
        module_timeout_seconds: float = 3.0,
    ) -> None:
        self.modules = modules
        self.max_workers = max_workers
        self.module_timeout_seconds = module_timeout_seconds
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="local-thought")
        self._closed = False

    def think(self, context: ReasoningContext, extra_modules: list[ThoughtModule] | None = None) -> Thought:
        if self._closed:
            raise RuntimeError("并行思考协调器已关闭")
        started = time.monotonic()
        modules = [*self.modules, *(extra_modules or [])]
        futures: dict[Future[Insight], str] = {
            self._executor.submit(module.analyze, context): module.name for module in modules
        }
        thought = Thought(context.text)
        for future, name in futures.items():
            remaining = max(0.001, self.module_timeout_seconds - (time.monotonic() - started))
            try:
                thought.insights.append(future.result(timeout=remaining))
            except Exception as exc:
                thought.warnings.append(f"模块 {name} 未完成：{type(exc).__name__}: {exc}")
        thought.elapsed_ms = (time.monotonic() - started) * 1000
        return thought

    def close(self) -> None:
        if not self._closed:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._closed = True
