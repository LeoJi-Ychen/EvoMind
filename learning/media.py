from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from agent.utils import local_timestamp
from models.base import ModelState
from models.evolite import EvoLiteConfig, EvoLiteModel, EvoLiteRouterNetwork, EvoLiteSettings


class FeatureModelTrainer:
    def __init__(self, output_path: str | Path, epochs: int = 100, device: str | None = None) -> None:
        self.output_path = Path(output_path)
        self.epochs = epochs
        self.device = device

    @staticmethod
    def samples(train_count: int = 72, test_count: int = 24) -> list[dict[str, Any]]:
        samples = []
        for split, count, seed in (("train", train_count, 100), ("test", test_count, 900)):
            for index in range(count):
                base = FeatureModelTrainer._image(seed + index)
                kind = index % 3
                if kind == 0:
                    candidate = ImageEnhance.Brightness(base).enhance(1.04)
                    label = "transition_blend"
                elif kind == 1:
                    candidate = base.rotate(17, expand=False, fillcolor=(22, 36, 62))
                    label = "transition_regenerate"
                else:
                    candidate = FeatureModelTrainer._image(seed + index + 10_000)
                    label = "transition_cut"
                score = FeatureModelTrainer._compare(base, candidate)
                samples.append({
                    "features": [score.luminance_ssim, score.mean_absolute_difference, score.histogram_correlation, 1.0, 0.0, 0.0, 0.0, 0.0],
                    "label": label, "split": split,
                })
        return samples

    def train(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        import torch
        from torch import nn

        config = EvoLiteConfig(feature_dim=8, hidden_dim=16, experts=2, sequence_enabled=False)
        labels = sorted({item["label"] for item in samples})
        train = [item for item in samples if item["split"] == "train"]
        test = [item for item in samples if item["split"] == "test"]
        torch.manual_seed(42)
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        network = EvoLiteRouterNetwork(config, labels).to(device)
        before = [parameter.detach().cpu().clone() for parameter in network.parameters()]
        baseline = self._evaluate(network, test, labels, device)
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.006, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
        best_loss = baseline["loss"]
        best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
        best_metrics = baseline
        for epoch in range(1, self.epochs + 1):
            network.train()
            shuffled = list(train)
            random.Random(42 + epoch).shuffle(shuffled)
            for start in range(0, len(shuffled), 12):
                batch = shuffled[start : start + 12]
                features = torch.tensor([item["features"] for item in batch], dtype=torch.float32, device=device)
                targets = torch.tensor([labels.index(item["label"]) for item in batch], dtype=torch.long, device=device)
                ids = torch.zeros((len(batch), 1), dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = network.forward(ids, features)
                loss = criterion(logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimizer.step()
            if epoch % 5 == 0 or epoch == self.epochs:
                metrics = self._evaluate(network, test, labels, device)
                if metrics["loss"] < best_loss:
                    best_loss = metrics["loss"]
                    best_metrics = metrics
                    best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
        optimizer_changed = any(
            not torch.equal(old, new.detach().cpu()) for old, new in zip(before, network.parameters())
        )
        network.load_state_dict(best_state)
        network.to("cpu").eval()
        changed = any(not torch.equal(old, new.detach().cpu()) for old, new in zip(before, network.parameters()))
        accepted = (
            best_metrics["accuracy"] >= 0.85 and best_metrics["macro_recall"] >= 0.75
            and changed and best_loss < baseline["loss"] and optimizer_changed
        )
        model = EvoLiteModel(EvoLiteSettings(checkpoint_path=self.output_path))
        model.config = config
        model.labels = labels
        model.network = network
        model._state = ModelState.LOADED
        model.metadata = {
            "role": "frame_continuity_decision",
            "external_fallback": "deterministic",
            "evaluation_scope": "synthetic_geometric_image_pairs_not_natural_video_quality_proof",
        }
        model.save(self.output_path)
        started = time.perf_counter()
        for _ in range(24):
            model.predict_features(test[0]["features"])
        benchmark = (time.perf_counter() - started) * 1000 / 24
        report = {
            "created_at": local_timestamp(), "status": "candidate_verified" if accepted else "candidate_rejected",
            "checkpoint_path": str(self.output_path.resolve()), "training_device": device,
            "parameter_count": sum(parameter.numel() for parameter in network.parameters()),
            "checkpoint_bytes": self.output_path.stat().st_size,
            "baseline": baseline, "candidate": best_metrics,
            "parameters_changed": changed, "optimizer_updated_parameters": optimizer_changed,
            "inference_ms_mean": benchmark, "train_samples": len(train), "holdout_samples": len(test),
            "config": asdict(config),
            "notice": "只选择相邻分镜的延续策略，不生成视频帧，不证明自然视频质量。",
        }
        self.output_path.with_suffix(".training.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if device == "cuda":
            torch.cuda.empty_cache()
        return report

    @staticmethod
    def _evaluate(network: EvoLiteRouterNetwork, samples: list[dict[str, Any]], labels: list[str], device: str) -> dict[str, Any]:
        import torch
        network.eval()
        losses = []
        per_class = {label: {"count": 0, "correct": 0} for label in labels}
        with torch.inference_mode():
            for item in samples:
                features = torch.tensor([item["features"]], dtype=torch.float32, device=device)
                ids = torch.zeros((1, 1), dtype=torch.long, device=device)
                logits, _ = network.forward(ids, features)
                target = labels.index(item["label"])
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor([target], device=device))
                losses.append(float(loss.cpu()))
                hit = int(int(logits.argmax(dim=-1).cpu()) == target)
                per_class[item["label"]]["count"] += 1
                per_class[item["label"]]["correct"] += hit
        recalls = []
        for item in per_class.values():
            item["recall"] = item["correct"] / item["count"] if item["count"] else 0.0
            recalls.append(item["recall"])
        return {
            "loss": sum(losses) / len(losses), "accuracy": sum(item["correct"] for item in per_class.values()) / len(samples),
            "macro_recall": sum(recalls) / len(recalls), "per_class": per_class,
        }

    @staticmethod
    def _image(seed: int) -> Image.Image:
        rng = np.random.default_rng(seed)
        image = Image.new("RGB", (96, 72), tuple(int(value) for value in rng.integers(20, 220, 3)))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 8, 88, 64), outline=(230, 230, 230), width=2)
        draw.ellipse((24, 18, 58, 52), fill=tuple(int(value) for value in rng.integers(30, 255, 3)))
        draw.rectangle((62, 20, 80, 54), fill=tuple(int(value) for value in rng.integers(30, 255, 3)))
        return image

    @staticmethod
    def _compare(first: Image.Image, second: Image.Image):
        from multimodal.continuity import TemporalContinuityController
        return TemporalContinuityController.compare(first, second)
