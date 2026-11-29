from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor, wait

from reasoning.base import Insight, ReasoningContext, Thought, ThoughtModule


class ReasoningCoordinator:
    def __init__(
        self,
        modules: list[ThoughtModule],
        max_workers: int = 5,
        module_timeout_seconds: float = 3.0,
        no_progress_seconds: float = 120.0,
    ) -> None:
        self.modules = modules
        self.max_workers = max_workers
        self.module_timeout_seconds = module_timeout_seconds
        self.no_progress_seconds = no_progress_seconds
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="local-thought")
        self._closed = False

    def think(self, context: ReasoningContext, extra_modules: list[ThoughtModule] | None = None) -> Thought:
        if self._closed:
            raise RuntimeError("并行思考协调器已关闭")
        started = time.monotonic()
        last_progress = started
        modules = [*self.modules, *(extra_modules or [])]
        futures: dict[Future[Insight], str] = {
            self._executor.submit(module.analyze, context): module.name for module in modules
        }
        thought = Thought(context.text)
        pending = set(futures)
        while pending:
            done, pending = wait(pending, timeout=min(1.0, self.no_progress_seconds) if self.no_progress_seconds > 0 else 1.0)
            for future in futures:
                if future not in done:
                    continue
                name = futures[future]
                try:
                    thought.insights.append(future.result())
                except Exception as exc:
                    thought.warnings.append(f"模块 {name} 未完成：{type(exc).__name__}: {exc}")
            if done:
                last_progress = time.monotonic()
            now = time.monotonic()
            if self.module_timeout_seconds > 0 and now - started >= self.module_timeout_seconds:
                thought.warnings.extend(f"模块 {futures[future]} 达到后备时间限制" for future in pending)
                break
            if self.no_progress_seconds > 0 and now - last_progress >= self.no_progress_seconds:
                thought.warnings.extend(f"模块 {futures[future]} 无可观察进展，已停止等待" for future in pending)
                break
        thought.elapsed_ms = (time.monotonic() - started) * 1000
        return thought

    def close(self) -> None:
        if not self._closed:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._closed = True
