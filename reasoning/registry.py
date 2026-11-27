from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from agent.utils import local_timestamp
from reasoning.base import Insight, ReasoningContext, ThoughtModule


class CompositeThoughtModule(ThoughtModule):
    def __init__(self, record: dict[str, Any], components: list[ThoughtModule]) -> None:
        self.name = f"derived:{record['name']}"
        self.record = record
        self.components = components
        self.description = "由已有只读分析模块组合而成的衍生思考策略，不是新神经网络"

    def analyze(self, context: ReasoningContext) -> Insight:
        insights = [module.analyze(context) for module in self.components]
        evidence = [item for insight in insights for item in insight.evidence][:20]
        confidence = sum(item.confidence for item in insights) / len(insights)
        return Insight(
            self.name,
            "组合分析：" + "；".join(item.summary for item in insights),
            confidence,
            evidence,
            {"derived": True, "components": [module.name for module in self.components], "record_id": self.record["id"]},
        )


class ThoughtModuleRegistry:
    def __init__(self, storage_path: str | Path, base_modules: list[ThoughtModule]) -> None:
        self.path = Path(storage_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.base_modules = {module.name: module for module in base_modules}
        self._lock = threading.RLock()
        self.warning: str | None = None
        self._records: list[dict[str, Any]] = []
        try:
            self._load()
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.warning = f"衍生思考模块配置不可用：{exc}"

    def _load(self) -> None:
        if not self.path.exists():
            return
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        records = payload.get("modules", []) if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError("衍生模块必须是数组")
        self._records = [dict(record) for record in records if isinstance(record, dict)]

    def _save(self) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"modules": self._records}, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def derive(
        self,
        name: str,
        component_names: list[str],
        source_task: str | None = None,
        evaluation_score: float | None = None,
    ) -> dict[str, Any]:
        name = name.strip()
        if not re.fullmatch(r"[\w\u4e00-\u9fff-]{1,60}", name):
            raise ValueError("模块名称只能包含中英文、数字、下划线和连字符")
        components = list(dict.fromkeys(component_names))
        if len(components) < 2 or any(component not in self.base_modules for component in components):
            raise ValueError("衍生模块至少组合两个不同的基础模块，且不允许递归组合")
        if evaluation_score is not None and not 0.0 <= evaluation_score <= 1.0:
            raise ValueError("评估分数必须在 0 到 1 之间")
        with self._lock:
            if source_task:
                existing = next((item for item in self._records if item.get("source_task") == source_task), None)
                if existing:
                    return dict(existing)
            if any(item.get("name") == name for item in self._records):
                raise ValueError(f"衍生模块名称已存在：{name}")
            record = {
                "id": max((int(item.get("id", 0)) for item in self._records), default=0) + 1,
                "name": name, "kind": "composite", "components": components,
                "enabled": evaluation_score is not None and evaluation_score >= 0.8,
                "evaluation_score": evaluation_score, "source_task": source_task,
                "created_at": local_timestamp(),
            }
            self._records.append(record)
            self._save()
        return dict(record)

    def derive_from_feedback(self, task_id: str, rating: int, thought: dict[str, Any]) -> dict[str, Any] | None:
        if rating < 4:
            return None
        components = [name for name in thought.get("modules", []) if name in self.base_modules]
        return self.derive(f"经验_{task_id}", components, source_task=task_id, evaluation_score=rating / 5)

    def enabled_modules(self) -> list[CompositeThoughtModule]:
        modules: list[CompositeThoughtModule] = []
        with self._lock:
            records = [dict(item) for item in self._records if item.get("enabled")]
        for record in records:
            components = [self.base_modules[name] for name in record.get("components", []) if name in self.base_modules]
            if len(components) >= 2:
                modules.append(CompositeThoughtModule(record, components))
        return modules

    def set_enabled(self, module_id: int, enabled: bool) -> dict[str, Any]:
        with self._lock:
            for record in self._records:
                if int(record.get("id", -1)) == module_id:
                    record["enabled"] = bool(enabled)
                    record["updated_at"] = local_timestamp()
                    self._save()
                    return dict(record)
        raise KeyError(f"衍生模块不存在：{module_id}")

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._records]
