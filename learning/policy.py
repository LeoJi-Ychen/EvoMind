from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from agent.utils import local_timestamp


class BrainPolicy:
    def __init__(self, storage_path: str | Path) -> None:
        self.path = Path(storage_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.warning: str | None = None
        self._data: dict[str, Any] = {"weights": {}, "updates": []}
        try:
            self._load()
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.warning = f"多脑策略文件不可用：{exc}"

    def _load(self) -> None:
        if self.path.exists():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("weights", {}), dict):
                raise ValueError("策略文件格式无效")
            self._data = {"weights": payload.get("weights", {}), "updates": payload.get("updates", [])}

    def weight(self, brain_name: str) -> float:
        with self._lock:
            value = self._data["weights"].get(brain_name, 1.0)
        return max(0.25, min(float(value), 2.0))

    def update(self, brain_name: str, rating: int, task_id: str) -> float:
        if rating not in {1, 2, 3, 4, 5}:
            raise ValueError("评分必须是 1 到 5")
        with self._lock:
            old = self.weight(brain_name)
            new = max(0.25, min(old + (rating - 3) * 0.05, 2.0))
            self._data["weights"][brain_name] = round(new, 4)
            self._data["updates"].append({
                "task_id": task_id, "brain": brain_name, "rating": rating,
                "old_weight": old, "new_weight": new, "created_at": local_timestamp(),
                "scope": "candidate_selection_policy_not_neural_weights",
            })
            self._data["updates"] = self._data["updates"][-200:]
            self._save()
        return new

    def _save(self) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "weights": dict(self._data["weights"]), "update_count": len(self._data["updates"]),
                "scope": "候选选择策略，不是神经网络权重", "warning": self.warning,
            }
