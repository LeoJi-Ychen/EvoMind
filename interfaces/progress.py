from __future__ import annotations

import threading
import time

from agent.progress import ProgressEvent


class ProgressMonitor:
    def __init__(self, interval_seconds: float = 5.0, immediate: bool = True) -> None:
        self.interval_seconds = interval_seconds
        self.immediate = immediate
        self._started = 0.0
        self._current = "等待任务"
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_print = 0.0

    def start(self, task_id: str, user_input: str) -> None:
        if self._thread and self._thread.is_alive():
            self._stop.set()
            self._thread.join(timeout=1.0)
        self._stop.clear()
        self._started = time.monotonic()
        self._current = "感知输入并准备认知任务"
        if self.immediate:
            print(self._current, flush=True)
        self._thread = threading.Thread(target=self._heartbeat, name="evomind-progress", daemon=True)
        self._thread.start()

    def __call__(self, event: ProgressEvent) -> None:
        with self._lock:
            self._current = f"[{event.elapsed_seconds:6.1f}s] {event.message}"
            kind = getattr(event, "kind", "")
            frequent = kind == "model_progress" or (kind == "tool_progress" and "流式生成" in event.message)
            now = time.monotonic()
            if self.immediate and (not frequent or now - self._last_print >= 1.0):
                print(self._current, flush=True)
                self._last_print = now

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            with self._lock:
                elapsed = time.monotonic() - self._started
                print(f"[{elapsed:6.1f}s] 进行中：{self._current.rsplit('] ', 1)[-1]}", flush=True)

    def stop(self, status: str) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self.immediate:
            print(f"[{time.monotonic() - self._started:6.1f}s] 任务结束：{status}", flush=True)
