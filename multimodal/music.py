from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from multimodal.encoder import MediaEncoder
from multimodal.hub import SpecialistModelHub


class MusicAnalyzer:
    LABELS = [
        "pop music", "rock music", "jazz music", "classical music", "electronic music",
        "hip hop music", "ambient music", "instrumental music", "speech", "sound effects",
    ]
    MOODS = ["calm music", "energetic music", "melancholic music", "happy music", "dramatic music"]

    def __init__(
        self, hub: SpecialistModelHub, model_path: str | Path,
        embedding_directory: str | Path = "data/embeddings", max_seconds: float = 120.0,
    ) -> None:
        self.hub = hub
        self.model_path = Path(model_path)
        self.embedding_directory = Path(embedding_directory)
        self.embedding_directory.mkdir(parents=True, exist_ok=True)
        self.max_seconds = max_seconds
        self.model: Any = None
        self.processor: Any = None
        self.device = "cpu"
        self.dtype: Any = None

    def analyze(self, path: str | Path, labels: list[str] | None = None) -> dict[str, Any]:
        samples, rate = MediaEncoder.read_audio(path, 48000, max_seconds=self.max_seconds)
        if samples.size < rate // 100:
            raise ValueError("音频为空或过短，无法进行音乐分析")
        features = self._features(samples, rate)
        if not self.available:
            semantic = {
                "backend": "unavailable", "notice": "CLAP 未完整部署；当前仅提供声学特征，不推断风格或情绪",
            }
        else:
            semantic = self.hub.run("music_analysis", self.load, lambda model: self._semantic(samples, rate, labels or self.LABELS))
        source_duration = float(MediaEncoder.probe(path)["duration_seconds"])
        return {
            "path": str(path), "features": features, "semantic": semantic,
            "analysis_seconds": min(self.max_seconds, len(samples) / rate),
            "truncated": source_duration > len(samples) / rate + 0.05,
            "scope": "声学特征和零样本相似度候选，不是对音乐风格、调式或情绪的确定鉴定",
        }

    @property
    def available(self) -> bool:
        return (self.model_path / "config.json").is_file() and (self.model_path / "pytorch_model.bin").is_file()

    def load(self) -> MusicAnalyzer:
        import torch
        from transformers import ClapModel, ClapProcessor
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.processor = ClapProcessor.from_pretrained(self.model_path, local_files_only=True)
        self.model = ClapModel.from_pretrained(
            self.model_path, local_files_only=True, torch_dtype=self.dtype,
        ).to(self.device).eval()
        return self

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _semantic(self, samples: np.ndarray, rate: int, labels: list[str]) -> dict[str, Any]:
        import torch
        if len(samples) < rate // 2:
            raise ValueError("CLAP 语义分析至少需要 0.5 秒音频")
        if not 1 <= len(labels) <= 24 or any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError("CLAP 候选标签必须是 1 到 24 个非空文本")
        text_inputs = self.processor(
            text=labels + self.MOODS, return_tensors="pt",
            padding=True, truncation=True, max_length=77,
        )
        text_inputs = {key: value.to(self.device) for key, value in text_inputs.items()}
        embeddings = []
        with torch.inference_mode():
            text_features = torch.nn.functional.normalize(self.model.get_text_features(**text_inputs), dim=-1).detach().cpu().float()
            for start in range(0, len(samples), rate * 5):
                chunk = samples[start:start + rate * 10]
                if len(chunk) < rate // 2:
                    continue
                inputs = self.processor(audios=chunk, sampling_rate=rate, return_tensors="pt", truncation="rand_loop")
                inputs = {
                    key: value.to(self.device, dtype=self.dtype) if key == "input_features" else value.to(self.device)
                    for key, value in inputs.items()
                }
                audio_features = torch.nn.functional.normalize(self.model.get_audio_features(**inputs), dim=-1)
                embeddings.append(audio_features[0].detach().cpu().float())
            embedding = torch.nn.functional.normalize(torch.stack(embeddings).mean(dim=0), dim=-1)
            logits = embedding @ text_features.T
            scale = float(self.model.logit_scale.exp().detach().cpu()) if hasattr(self.model, "logit_scale") else 1.0
            scores = torch.softmax(logits * scale, dim=-1).float().cpu().numpy()
        digest = hashlib.sha256(np.ascontiguousarray(samples).tobytes()).hexdigest()
        embedding_path = self.embedding_directory / f"music_{digest}.npy"
        np.save(embedding_path, embedding.numpy())
        return {
            "backend": "laion_clap_htsat_unfused", "window_count": len(embeddings),
            "embedding_path": str(embedding_path), "embedding_dimensions": int(embedding.shape[0]),
            "genre_candidates": self._rank(labels, scores[:len(labels)]),
            "mood_candidates": self._rank(self.MOODS, scores[len(labels):]),
            "score_scope": "相对零样本 softmax 相似度，不是统计意义上的真实类别概率",
        }

    @staticmethod
    def _rank(labels: list[str], scores: np.ndarray) -> list[dict[str, Any]]:
        return [
            {"label": labels[index], "score": float(scores[index])}
            for index in np.argsort(scores)[::-1][:min(5, len(labels))]
        ]

    @staticmethod
    def _features(samples: np.ndarray, rate: int) -> dict[str, Any]:
        import librosa
        y = librosa.resample(samples, orig_sr=rate, target_sr=22050)
        rate = 22050
        seconds = len(y) / rate
        onset = librosa.onset.onset_detect(y=y, sr=rate)
        rms = librosa.feature.rms(y=y)[0]
        result = {
            "sample_rate": rate, "duration_seconds": seconds,
            "onset_count": int(len(onset)), "onset_density_per_second": float(len(onset) / seconds),
            "rms_mean": float(np.mean(rms)), "rms_p95": float(np.percentile(rms, 95)),
            "spectral_centroid_mean": float(np.mean(librosa.feature.spectral_centroid(y=y, sr=rate))),
            "zero_crossing_rate_mean": float(np.mean(librosa.feature.zero_crossing_rate(y))),
        }
        if seconds >= 2:
            tempo, _ = librosa.beat.beat_track(y=y, sr=rate)
            result["tempo_bpm"] = float(np.ravel(tempo)[0])
        else:
            result["tempo_bpm"] = None
        if len(y) >= 512:
            chroma = librosa.feature.chroma_stft(y=y, sr=rate).mean(axis=1)
            result["key_candidate"] = MusicAnalyzer._key(chroma)
        else:
            result["key_candidate"] = None
        return result

    @staticmethod
    def _key(chroma: np.ndarray) -> dict[str, Any] | None:
        if not np.linalg.norm(chroma):
            return None
        major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
        minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
        notes = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        candidates = []
        for root in range(12):
            for mode, profile in (("major", major), ("minor", minor)):
                template = np.roll(profile, root)
                score = float(np.dot(chroma, template) / (np.linalg.norm(chroma) * np.linalg.norm(template)))
                candidates.append((score, f"{notes[root]} {mode}"))
        score, name = max(candidates)
        return {"name": name, "correlation": score, "method": "chroma_profile_correlation"}
