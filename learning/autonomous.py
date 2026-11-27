from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from agent.utils import local_timestamp


class AutonomousTrainingController:
    def __init__(
        self,
        agent,
        enabled: bool,
        min_samples: int,
        max_steps: int,
        state_path: str | Path,
    ) -> None:
        self.agent = agent
        self.enabled = enabled
        self.min_samples = min_samples
        self.max_steps = max_steps
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {
            "status": "idle", "last_trained_sample_count": 0,
            "last_attempt_sample_count": 0, "last_report": None, "last_error": None,
            "promotion_decisions": [],
        }
        self._load()
        self._thread = threading.Thread(target=self._worker, name="singularity-autonomous-training", daemon=True)
        if self.enabled:
            self._thread.start()

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            stored = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                self._state.update(stored)
        except (OSError, json.JSONDecodeError):
            self._state["last_error"] = "自主训练状态文件损坏，使用新状态"

    def notify(self, force: bool = False) -> None:
        if self.enabled and (force or self._eligible_count() >= self.min_samples):
            self._wake.set()

    def _eligible_count(self) -> int:
        try:
            return self.agent.experience.training_sample_count()
        except Exception:
            return 0

    def _worker(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=1.0)
            self._wake.clear()
            if self._stop.is_set():
                break
            count = self._eligible_count()
            with self._lock:
                busy = self._state["status"] == "running"
                attempted = self._state["last_attempt_sample_count"]
            if busy or count < self.min_samples or count <= attempted:
                continue
            with self._lock:
                self._state.update(status="running", last_attempt_sample_count=count, last_error=None)
                self._save()
            try:
                samples = self.agent.config.workspace_dir / "autonomous_training.jsonl"
                self.agent.experience.export_jsonl(samples)
                report = self.agent.optimize_weights(samples.name, self.max_steps)
                decision = self.agent.evaluate_candidate_promotion(report)
                with self._lock:
                    self._state.update(
                        status="idle", last_trained_sample_count=count, last_report=report,
                        last_error=None,
                    )
                    self._state["promotion_decisions"].append(decision)
                    self._state["promotion_decisions"] = self._state["promotion_decisions"][-20:]
                    self._save()
            except Exception as exc:
                with self._lock:
                    self._state.update(status="failed", last_error=str(exc))
                    self._save()
            self.notify()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "enabled": self.enabled, "eligible_samples": self._eligible_count(),
                "min_samples": self.min_samples, "max_steps": self.max_steps,
                "scope": "自主候选训练；晋级受独立评估与运行时兼容性约束",
            }

    def _save(self) -> None:
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._state, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.state_path)

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)
