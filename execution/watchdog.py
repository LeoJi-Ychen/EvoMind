from __future__ import annotations

import threading
import time
from typing import Any, Callable


class ExecutionWatchdog:
    def __init__(
        self,
        stalled_after_seconds: float = 120.0,
        check_interval_seconds: float = 1.0,
        on_stall: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.stalled_after_seconds = max(0.0, stalled_after_seconds)
        self.check_interval_seconds = max(0.005, check_interval_seconds)
        self.on_stall = on_stall
        self.clock = clock
        self.last_progress = clock()
        self.last_event = "created"
        self.stalled = False
        self.reason = ""
        self.recovery_count = 0
        self.heartbeat_count = 0
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None

    def start(self) -> ExecutionWatchdog:
        self.last_progress = self.clock()
        self.last_event = "started"
        if self.stalled_after_seconds > 0 and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="evomind-watchdog", daemon=True)
            self._thread.start()
        return self

    def heartbeat(self, event: Any = None) -> None:
        with self._lock:
            if self.stalled:
                return
            self.last_progress = self.clock()
            self.last_event = str(getattr(event, "kind", event or "progress"))[:100]
            self.heartbeat_count += 1

    def check_stalled(self) -> bool:
        with self._lock:
            if self.stalled_after_seconds <= 0 or self._stop.is_set() or self.stalled:
                return self.stalled
            if self.clock() - self.last_progress < self.stalled_after_seconds:
                return False
            self.stalled = True
            self.reason = f"超过 {self.stalled_after_seconds:g} 秒没有可观察前向进展（最后事件：{self.last_event}）"
            reason = self.reason
        if self.on_stall:
            self.on_stall(reason)
        return True

    def recover(self) -> None:
        with self._lock:
            self.stalled = False
            self.reason = ""
            self.last_progress = self.clock()
            self.last_event = "recovered_after_stalled_step"
            self.recovery_count += 1

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "stalled": self.stalled, "reason": self.reason, "last_event": self.last_event,
                "inactive_seconds": max(0.0, self.clock() - self.last_progress),
                "heartbeat_count": self.heartbeat_count, "recovery_count": self.recovery_count,
                "mode": "forward_progress_not_total_duration",
            }

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def _run(self) -> None:
        while not self._stop.wait(self.check_interval_seconds):
            self.check_stalled()
