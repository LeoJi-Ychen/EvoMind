from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from models.base import BaseModel, ModelRequest, ModelResponse, ModelState
from models.rule_based import RuleBasedModel

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


EVOLITE_LABELS = {
    "calculate", "datetime", "remember", "recall", "knowledge", "file_read", "file_write",
    "file_search", "system_info", "task_history", "web_search", "web_fetch",
    "creative_lyrics", "creative_article", "code_write", "document_read", "document_write", "help", "dialogue", "unknown",
    "shot_close_up", "shot_wide", "shot_tracking", "shot_static", "shot_documentary", "shot_dreamlike",
    "voice_calm", "voice_bright", "voice_serious", "voice_warm",
    "transition_cut", "transition_blend", "transition_regenerate",
}


@dataclass(slots=True)
class EvoLiteConfig:
    vocab_size: int = 4096
    embedding_dim: int = 32
    hidden_dim: int = 48
    experts: int = 4
    max_length: int = 128
    feature_dim: int = 4096
    sequence_enabled: bool = False
    min_confidence: float = 0.82
    min_margin: float = 0.35
    device: str = "cpu"

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> EvoLiteConfig:
        return cls(**{key: values[key] for key in cls.__dataclass_fields__ if key in values})


class EvoLiteRouterNetwork(nn.Module if nn else object):
    def __init__(self, config: EvoLiteConfig, labels: list[str]) -> None:
        if nn is None:
            raise RuntimeError("EvoLite 需要本地 PyTorch")
        super().__init__()
        self.config = config
        self.labels = labels
        self.torch = torch
        self.feature_projection = nn.Sequential(
            nn.Linear(config.feature_dim, config.hidden_dim), nn.GELU(), nn.LayerNorm(config.hidden_dim),
        )
        if config.sequence_enabled:
            self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim, padding_idx=0)
            self.position_embedding = nn.Embedding(config.max_length, config.hidden_dim)
            self.input_projection = nn.Linear(config.embedding_dim, config.hidden_dim)
            self.local_conv = nn.Conv1d(config.hidden_dim, config.hidden_dim, kernel_size=3, groups=config.hidden_dim)
            self.value = nn.Linear(config.hidden_dim, config.hidden_dim)
            self.gate = nn.Linear(config.hidden_dim, config.hidden_dim)
            self.state_gate = nn.Linear(config.hidden_dim, config.hidden_dim)
            self.pool = nn.Linear(config.hidden_dim, 1)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(config.hidden_dim, config.hidden_dim * 2), nn.GELU(),
                nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            )
            for _ in range(config.experts)
        ])
        self.expert_router = nn.Linear(config.hidden_dim, config.experts)
        self.expert_scale = nn.Parameter(torch.tensor(0.1))
        self.classifier = nn.Linear(config.hidden_dim, len(labels))

    def forward(self, token_ids: Any, semantic_features: Any = None) -> tuple[Any, Any]:
        torch = self.torch
        if semantic_features is None:
            semantic_features = torch.zeros(
                token_ids.shape[0], self.config.feature_dim,
                device=token_ids.device, dtype=self.feature_projection[0].weight.dtype,
            )
        features = self.feature_projection(semantic_features)
        if not self.config.sequence_enabled:
            route = torch.softmax(self.expert_router(features), dim=-1)
            expert_values = torch.stack([expert(features) for expert in self.experts], dim=1)
            hidden = features + self.expert_scale * (route.unsqueeze(-1) * expert_values).sum(dim=1)
            return self.classifier(hidden), route.unsqueeze(1)
        mask = token_ids.ne(0)
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        embedded = self.input_projection(self.embedding(token_ids)) + self.position_embedding(positions).unsqueeze(0)
        hidden = embedded.transpose(1, 2)
        hidden = torch.nn.functional.pad(hidden, (2, 0))
        hidden = self.local_conv(hidden).transpose(1, 2)
        hidden = torch.nn.functional.gelu(self.value(hidden)) * torch.sigmoid(self.gate(hidden))
        weights = torch.sigmoid(self.state_gate(hidden)) * mask.unsqueeze(-1)
        state = torch.cumsum(weights * hidden, dim=1) / torch.cumsum(weights, dim=1).clamp_min(1e-4)
        hidden = hidden + state
        route = torch.softmax(self.expert_router(hidden), dim=-1)
        expert_values = torch.stack([expert(hidden) for expert in self.experts], dim=2)
        hidden = hidden + self.expert_scale * (route.unsqueeze(-1) * expert_values).sum(dim=2)
        scores = self.pool(hidden).squeeze(-1).masked_fill(~mask, -1e4)
        pooled = (torch.softmax(scores, dim=1).unsqueeze(-1) * hidden * mask.unsqueeze(-1)).sum(dim=1)
        pooled = pooled + features
        return self.classifier(pooled), route



@dataclass(slots=True)
class EvoLiteSettings:
    checkpoint_path: Path | None = None
    config: EvoLiteConfig | None = None
    min_confidence: float | None = None
    min_margin: float | None = None


class EvoLiteModel(BaseModel):
    architecture = "evolite_hashed_feature_moe_router"
    description = "自研稳定词元哈希特征、可选局部序列编码和轻量专家路由；仅做意图分类，不是通用生成模型"
    is_trained_language_model = False

    def __init__(self, settings: EvoLiteSettings | None = None) -> None:
        super().__init__()
        self.settings = settings or EvoLiteSettings()
        self.config = self.settings.config or EvoLiteConfig()
        self.labels: list[str] = []
        self.network: EvoLiteRouterNetwork | None = None
        self.metadata: dict[str, Any] = {}
        self._inference_lock = threading.Lock()
        self._argument_parser = RuleBasedModel()
        self.last_diagnostics: dict[str, Any] = {}

    def initialize(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("EvoLite 需要本地 PyTorch；仅在使用该自研模块时需要") from exc
        self._state = ModelState.READY

    def load(self, checkpoint: str | Path | None = None) -> None:
        import torch
        path = Path(checkpoint) if checkpoint else self.settings.checkpoint_path
        if path is None or not path.is_file():
            raise FileNotFoundError(f"EvoLite 检查点不存在：{path or '未配置'}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.config = EvoLiteConfig.from_dict(payload["config"])
        self.metadata = dict(payload.get("metadata", {}))
        self.labels = list(payload["labels"])
        if len(self.labels) < 2 or any(label not in EVOLITE_LABELS for label in self.labels):
            raise ValueError("EvoLite 检查点包含不支持的标签")
        if not {"unknown", "dialogue"}.intersection(self.labels) and self.metadata.get("external_fallback") != "deterministic":
            raise ValueError("EvoLite 检查点缺少回退类别")
        self.network = EvoLiteRouterNetwork(self.config, self.labels)
        self.network.load_state_dict(payload["state_dict"])
        self.network.to(self.config.device).eval()
        self._checkpoint = path.resolve()
        self._state = ModelState.LOADED

    def predict(self, request: ModelRequest) -> ModelResponse:
        if self._state != ModelState.LOADED or self.network is None:
            return ModelResponse("unknown", 0.0, source_text=request.text, unsupported_reason="EvoLite 尚未加载")
        import torch
        text = request.text.strip()
        with self._inference_lock, torch.inference_mode():
            ids = torch.tensor([self.encode(text, self.config.max_length, self.config.vocab_size)], dtype=torch.long, device=self.config.device)
            features = torch.tensor([self.text_features(text, self.config.feature_dim)], dtype=torch.float32, device=self.config.device)
            logits, route = self.network.forward(ids, features)
            probabilities = torch.softmax(logits, dim=-1)[0]
            confidence, index = probabilities.max(dim=0)
            top = torch.topk(probabilities, min(2, len(self.labels)))
            margin = float((top.values[0] - top.values[-1]).cpu())
            confidence_value = float(confidence.cpu())
            label = self.labels[int(index.cpu())]
        minimum_confidence = self.settings.min_confidence or self.config.min_confidence
        minimum_margin = self.settings.min_margin or self.config.min_margin
        self.last_diagnostics = {
            "label": label, "confidence": confidence_value, "margin": margin,
            "parameters": sum(parameter.numel() for parameter in self.network.parameters()),
            "checkpoint_bytes": self._checkpoint.stat().st_size if self._checkpoint else None,
            "complexity": (
                "O(text_characters + feature_dim * hidden_dim + experts * hidden_dim^2)"
                if not self.config.sequence_enabled
                else "O(sequence_length * hidden_dim * experts + feature_dim * hidden_dim)"
            ),
        }
        if confidence_value < minimum_confidence or margin < minimum_margin or label in {"unknown", "dialogue"}:
            return ModelResponse(
                "unknown", confidence_value, source_text=text,
                reasoning="EvoLite 自研轻量神经路由；置信度不足或需要主模型",
                unsupported_reason="EvoLite 仅覆盖明确的小任务路由，已回退主模型",
            )
        intent = "creative" if label.startswith("creative_") else label
        parameters: dict[str, Any] = {}
        parsed = self._argument_parser.predict(ModelRequest(text=text))
        if parsed.intent == intent:
            parameters = dict(parsed.parameters)
        if label == "creative_lyrics":
            parameters = {"kind": "lyrics", "instruction": text}
        elif label == "creative_article":
            parameters = {"kind": "article", "instruction": text}
        return ModelResponse(
            intent, confidence_value, parameters, source_text=text,
            reasoning=f"EvoLite 自研轻量神经路由；分类置信度={confidence_value:.3f}，间隔={margin:.3f}",
        )

    def predict_features(self, features: list[float]) -> ModelResponse:
        if self._state != ModelState.LOADED or self.network is None:
            return ModelResponse("unknown", 0.0, unsupported_reason="EvoLite 尚未加载")
        import torch
        if len(features) != self.config.feature_dim:
            raise ValueError(f"特征维度必须为 {self.config.feature_dim}")
        with self._inference_lock, torch.inference_mode():
            token_ids = torch.zeros((1, 1), dtype=torch.long, device=self.config.device)
            values = torch.tensor([features], dtype=torch.float32, device=self.config.device)
            logits, _ = self.network.forward(token_ids, values)
            probabilities = torch.softmax(logits, dim=-1)[0]
            confidence, index = probabilities.max(dim=0)
            top = torch.topk(probabilities, min(2, len(self.labels)))
            margin = float((top.values[0] - top.values[-1]).cpu())
            label = self.labels[int(index.cpu())]
        confidence_value = float(confidence.cpu())
        self.last_diagnostics = {"label": label, "confidence": confidence_value, "margin": margin}
        if (
            confidence_value < (self.settings.min_confidence or self.config.min_confidence)
            or margin < (self.settings.min_margin or self.config.min_margin)
            or label in {"unknown", "dialogue"}
        ):
            return ModelResponse("unknown", confidence_value, reasoning="EvoLite 专业模型不确定，使用确定性回退")
        return ModelResponse(label, confidence_value, reasoning=f"EvoLite 专业模型：{label}，间隔={margin:.3f}")

    def train(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        from learning.evolite import EvoLiteTrainer
        return EvoLiteTrainer(self.settings).train(samples)

    def save(self, destination: str | Path) -> Path:
        import torch
        if self.network is None:
            raise RuntimeError("没有可保存的 EvoLite 权重")
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save({
            "format_version": 1, "config": asdict(self.config), "labels": self.labels,
            "state_dict": self.network.state_dict(), "metadata": self.metadata,
        }, temporary)
        temporary.replace(path)
        return path

    def unload(self) -> None:
        self.network = None
        super().unload()

    def status(self) -> dict[str, Any]:
        status = super().status()
        status.update({
            "model_role": "intent_router_not_generative_language_model",
            "parameters": sum(parameter.numel() for parameter in self.network.parameters()) if self.network else 0,
            "checkpoint_bytes": self._checkpoint.stat().st_size if self._checkpoint else None,
            "labels": self.labels, "device": self.config.device,
            "last_diagnostics": self.last_diagnostics,
            "architecture_owner": "EvoMind project custom neural routing architecture",
        })
        return status

    @staticmethod
    def text_features(text: str, dimension: int) -> list[float]:
        words = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text.casefold()[:512])
        tokens: list[str] = []
        for word in words:
            if word.isascii():
                tokens.append(f"word:{word}")
                for size in (3, 4):
                    tokens.extend(f"char:{word[index:index + size]}" for index in range(max(0, len(word) - size + 1)))
            else:
                for size in (2, 3):
                    tokens.extend(f"char:{word[index:index + size]}" for index in range(max(0, len(word) - size + 1)))
        tokens.extend(f"pair:{left}_{right}" for left, right in zip(words, words[1:]))
        features = [0.0] * dimension
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            index = int.from_bytes(digest[1:], "big") % dimension
            sign = 1.0 if digest[0] & 1 else -1.0
            features[index] += sign
        norm = sum(value * value for value in features) ** 0.5
        return [value / norm for value in features] if norm else features

    @staticmethod
    def encode(text: str, max_length: int, vocab_size: int = 512) -> list[int]:
        values = [1]
        for character in text[: max(0, max_length - 1)]:
            digest = hashlib.blake2b(character.encode("utf-8"), digest_size=2).digest()
            values.append(2 + int.from_bytes(digest, "big") % (vocab_size - 2))
        values.extend([0] * (max_length - len(values)))
        return values[:max_length]
