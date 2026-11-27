from __future__ import annotations

from typing import Any

from models.generative import BaseGenerativeModel
from reasoning.base import Thought
from reasoning.creative import CreativeResult, CreativeWriter
from reasoning.ensemble import BrainEnsemble, EnsembleResult


class SingularityCore:
    def __init__(self, model: BaseGenerativeModel, ensemble: BrainEnsemble, creative_tokens: int = 640) -> None:
        self.model = model
        self.ensemble = ensemble
        self.creative = CreativeWriter(model, max_tokens=creative_tokens)
        self.integration = "embedded_local_cognitive_core"
        self._closed = False

    def respond(self, text: str, thought: Thought, task_id: str) -> EnsembleResult:
        return self.ensemble.respond(text, thought, task_id)

    def create(self, instruction: str, kind: str, thought: Thought, task_id: str) -> CreativeResult:
        return self.creative.write(instruction, kind, thought, task_id)

    def status(self) -> dict[str, Any]:
        return {
            "name": "奇点认知核心", "integration": self.integration,
            "model_architecture": self.model.architecture,
            "model_status": self.model.status(),
            "creative_writing": {"lyrics": True, "articles": True},
            "weights_origin": "本地开放权重；不是外部在线模型服务",
        }

    def close(self) -> None:
        if not self._closed:
            self.creative.close()
            self._closed = True
