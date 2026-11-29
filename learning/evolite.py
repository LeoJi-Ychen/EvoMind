from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent.utils import local_timestamp
from models.base import ModelState
from models.evolite import (
    EVOLITE_LABELS, EvoLiteConfig, EvoLiteModel, EvoLiteRouterNetwork, EvoLiteSettings,
)


class EvoLiteTrainer:
    def __init__(
        self,
        settings: EvoLiteSettings | None = None,
        epochs: int = 80,
        learning_rate: float = 0.005,
        batch_size: int = 16,
        seed: int = 42,
        device: str | None = None,
        label_scope: set[str] | None = None,
    ) -> None:
        if label_scope is not None and "unknown" not in label_scope:
            raise ValueError("受限 EvoLite 必须保留 unknown 回退类别")
        self.label_scope = label_scope
        self.settings = settings or EvoLiteSettings()
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.seed = seed
        self.device = device
        self.last_model: EvoLiteModel | None = None

    def train(self, samples: list[dict[str, Any]] | str | Path) -> dict[str, Any]:
        import torch
        from torch import nn

        examples = self._load_samples(samples)
        train_examples = [item for item in examples if item["split"] == "train"]
        test_examples = [item for item in examples if item["split"] == "test"]
        if not train_examples or not test_examples:
            raise ValueError("EvoLite 需要明确分离的 train/test 样本")
        config = self.settings.config or EvoLiteConfig()
        labels = sorted({item["intent"] for item in examples})
        if len(labels) < 2:
            raise ValueError("EvoLite 至少需要两类任务")
        torch.manual_seed(self.seed)
        random.seed(self.seed)
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        network = EvoLiteRouterNetwork(config, labels).to(device)
        before = [parameter.detach().cpu().clone() for parameter in network.parameters()]
        baseline = self._evaluate(network, test_examples, labels, device, config)
        optimizer = torch.optim.AdamW(network.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
        best_loss = baseline["loss"]
        best_accuracy = baseline["accuracy"]
        best_macro_recall = baseline["macro_recall"]
        best_per_class = baseline["per_class"]
        best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
        best_epoch = 0
        history = []
        stale_epochs = 0
        for epoch in range(1, self.epochs + 1):
            network.train()
            shuffled = list(train_examples)
            random.Random(self.seed + epoch).shuffle(shuffled)
            losses = []
            for start in range(0, len(shuffled), self.batch_size):
                batch = shuffled[start : start + self.batch_size]
                ids = torch.tensor([
                    EvoLiteModel.encode(item["text"], config.max_length, config.vocab_size) for item in batch
                ], dtype=torch.long, device=device)
                targets = torch.tensor([labels.index(item["intent"]) for item in batch], dtype=torch.long, device=device)
                features = torch.tensor([
                    EvoLiteModel.text_features(item["text"], config.feature_dim) for item in batch
                ], dtype=torch.float32, device=device)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = network.forward(ids, features)
                loss = criterion(logits, targets)
                if not torch.isfinite(loss):
                    raise RuntimeError("EvoLite 训练损失出现非有限值")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            if epoch == 1 or epoch % 5 == 0 or epoch == self.epochs:
                metrics = self._evaluate(network, test_examples, labels, device, config)
                history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses), **metrics})
                if metrics["loss"] < best_loss:
                    best_loss = metrics["loss"]
                    best_accuracy = metrics["accuracy"]
                    best_macro_recall = metrics["macro_recall"]
                    best_per_class = metrics["per_class"]
                    best_epoch = epoch
                    best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                if stale_epochs >= 12:
                    break
        optimizer_changed = any(
            not torch.equal(old, new.detach().cpu())
            for old, new in zip(before, network.parameters())
        )
        if not optimizer_changed:
            raise RuntimeError("EvoLite 优化器没有实际更新网络参数")
        network.load_state_dict(best_state)
        network.to("cpu").eval()
        changed = any(
            not torch.equal(old, new.detach().cpu())
            for old, new in zip(before, network.parameters())
        )
        output = self.settings.checkpoint_path or Path("checkpoints/evolite_router.pt")
        model = EvoLiteModel(self.settings)
        model.config = config
        model.labels = labels
        model.network = network
        model._state = ModelState.LOADED
        accepted = best_accuracy >= 0.85 and best_macro_recall >= 0.75 and changed and best_loss < baseline["loss"]
        model.metadata = {
            "architecture": "hashed_token_features_lightweight_moe" if not config.sequence_enabled else "gated_causal_local_convolution_normalized_state_lightweight_moe",
            "role": "small_intent_router_not_generative_language_model",
            "best_epoch": best_epoch, "holdout_accuracy": best_accuracy,
            "status": "candidate_verified" if accepted else "candidate_rejected_low_holdout",
        }
        model.save(output)
        model._checkpoint = output.resolve()
        benchmark = self._benchmark(model, test_examples[0]["text"])
        parameter_count = sum(parameter.numel() for parameter in network.parameters())
        report = {
            "created_at": local_timestamp(),
            "status": "candidate_verified" if accepted else "candidate_rejected_low_holdout",
            "checkpoint_path": str(output.resolve()), "training_device": device,
            "inference_device": config.device, "epochs_requested": self.epochs,
            "best_epoch": best_epoch, "train_samples": len(train_examples),
            "holdout_samples": len(test_examples), "label_count": len(labels),
            "label_scope": sorted(self.label_scope) if self.label_scope else "all_supported_tools",
            "parameter_count": parameter_count, "checkpoint_bytes": output.stat().st_size,
            "baseline_holdout": baseline, "candidate_holdout_accuracy": best_accuracy,
            "candidate_macro_recall": best_macro_recall, "per_class": best_per_class,
            "candidate_holdout_loss": best_loss, "parameters_changed": changed,
            "optimizer_updated_parameters": optimizer_changed,
            "inference_ms_mean": benchmark, "history": history,
            "dataset_sha256": self._digest(examples),
            "evaluation_scope": "small_synthetic_train_test_split_not_general_language_understanding",
            "notice": "只有受限意图路由；不是从零训练的大语言模型，不自动替换正式主模型。",
            "config": asdict(config),
        }
        report_path = output.with_suffix(".training.json")
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        model.metadata["training_report_path"] = str(report_path)
        self.last_model = model
        if device == "cuda":
            torch.cuda.empty_cache()
        return report

    def _evaluate(
        self, network: EvoLiteRouterNetwork, examples: list[dict[str, Any]], labels: list[str],
        device: str, config: EvoLiteConfig,
    ) -> dict[str, Any]:
        import torch
        network.eval()
        losses = []
        correct = 0
        per_class = {label: {"count": 0, "correct": 0} for label in labels}
        with torch.inference_mode():
            for item in examples:
                ids = torch.tensor([EvoLiteModel.encode(item["text"], config.max_length, config.vocab_size)], dtype=torch.long, device=device)
                features = torch.tensor([EvoLiteModel.text_features(item["text"], config.feature_dim)], dtype=torch.float32, device=device)
                logits, _ = network.forward(ids, features)
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor([labels.index(item["intent"])], device=device))
                losses.append(float(loss.cpu()))
                hit = int(int(logits.argmax(dim=-1).cpu()) == labels.index(item["intent"]))
                correct += hit
                per_class[item["intent"]]["count"] += 1
                per_class[item["intent"]]["correct"] += hit
        recalls = [item["correct"] / item["count"] for item in per_class.values() if item["count"]]
        for item in per_class.values():
            item["recall"] = item["correct"] / item["count"] if item["count"] else 0.0
        return {
            "loss": sum(losses) / len(losses), "accuracy": correct / len(examples),
            "macro_recall": sum(recalls) / len(recalls) if recalls else 0.0,
            "per_class": per_class,
        }

    @staticmethod
    def _benchmark(model: EvoLiteModel, text: str, repeat: int = 24) -> float:
        from models.base import ModelRequest
        model.predict(ModelRequest(text=text))
        started = time.perf_counter()
        for _ in range(repeat):
            model.predict(ModelRequest(text=text))
        return (time.perf_counter() - started) * 1000 / repeat

    def _load_samples(self, samples: list[dict[str, Any]] | str | Path) -> list[dict[str, Any]]:
        if isinstance(samples, (str, Path)):
            path = Path(samples)
            text = path.read_text(encoding="utf-8-sig")
            if path.suffix.casefold() == ".jsonl":
                samples = [json.loads(line) for line in text.splitlines() if line.strip()]
            else:
                samples = json.loads(text)
        normalized = []
        for item in samples:
            text = str(item.get("text", "")).strip()
            intent = str(item.get("intent", "")).strip()
            split = str(item.get("split", "train")).casefold()
            if not text or intent not in EVOLITE_LABELS or split not in {"train", "test"}:
                raise ValueError(f"无效 EvoLite 样本：{item}")
            if self.label_scope is not None and intent not in self.label_scope:
                intent = "unknown"
            normalized.append({"text": text, "intent": intent, "split": split})
        if not normalized:
            raise ValueError("EvoLite 没有有效训练样本")
        return normalized

    @staticmethod
    def _digest(examples: list[dict[str, Any]]) -> str:
        content = json.dumps(examples, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(content).hexdigest()
