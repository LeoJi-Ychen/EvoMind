from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np


class WhisperTranscriber:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.model: Any = None
        self._dll_directory_handle: Any = None

    def load(self) -> WhisperTranscriber:
        if not (self.model_path / "model.bin").is_file():
            raise FileNotFoundError(f"Whisper 模型不存在：{self.model_path}")
        if os.name == "nt":
            try:
                import torch
                cuda_libraries = Path(torch.__file__).parent / "lib"
                self._dll_directory_handle = os.add_dll_directory(str(cuda_libraries))
            except (ImportError, OSError):
                pass
        import ctranslate2
        from faster_whisper import WhisperModel
        cuda = ctranslate2.get_cuda_device_count() > 0
        self.model = WhisperModel(
            str(self.model_path), device="cuda" if cuda else "cpu",
            compute_type="float16" if cuda else "int8",
        )
        return self

    def transcribe(self, path: str | Path, language: str | None = None) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("语音识别模型未加载")
        segments, info = self.model.transcribe(
            str(path), language=language, beam_size=5, vad_filter=True, condition_on_previous_text=False,
        )
        items = [
            {"start": segment.start, "end": segment.end, "text": segment.text.strip()}
            for segment in segments
        ]
        return {
            "text": "".join(item["text"] for item in items).strip(),
            "segments": items, "language": info.language,
            "language_probability": info.language_probability, "duration": info.duration,
        }

    def unload(self) -> None:
        self.model = None


class MeloTTSSynthesizer:
    def __init__(self, model_directory: str | Path) -> None:
        self.directory = Path(model_directory)
        self.tts: Any = None
        self.sample_rate = 44100

    def load(self) -> MeloTTSSynthesizer:
        if not (self.directory / "model.onnx").is_file():
            raise FileNotFoundError(f"MeloTTS 模型不存在：{self.directory}")
        import sherpa_onnx
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(self.directory / "model.onnx"),
                    lexicon=str(self.directory / "lexicon.txt"),
                    tokens=str(self.directory / "tokens.txt"),
                    dict_dir=str(self.directory / "dict"),
                ),
                provider="cpu", num_threads=4, debug=False,
            ),
            max_num_sentences=1,
        )
        self.tts = sherpa_onnx.OfflineTts(config)
        self.sample_rate = self.tts.sample_rate
        return self

    def synthesize(
        self, text: str, speed: float = 1.0, pause_seconds: float = 0.18,
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, int]:
        if self.tts is None:
            raise RuntimeError("语音合成模型未加载")
        if isinstance(speed, bool) or not math.isfinite(float(speed)) or not 0.25 <= float(speed) <= 3.0:
            raise ValueError("语速必须位于 0.25 到 3.0 之间")
        if not 0 <= pause_seconds <= 2.0:
            raise ValueError("停顿时长必须位于 0 到 2 秒")
        chunks = self._chunks(text)
        if not chunks:
            raise ValueError("语音文本不能为空")
        from multimodal.encoder import MediaEncoder
        from multimodal.errors import MediaGenerationError
        samples = []
        for index, chunk in enumerate(chunks, 1):
            audio = self.tts.generate(chunk, sid=0, speed=float(speed))
            waveform = np.asarray(audio.samples, dtype=np.float32)
            if not waveform.size or not np.isfinite(waveform).all():
                raise MediaGenerationError(
                    "AUDIO_SYNTHESIS_INVALID", f"第 {index} 段语音包含空采样或非有限值", "speech_synthesis",
                )
            samples.append(waveform)
            if index < len(chunks):
                factor = 1.35 if chunk.endswith(("。", "！", "？", ".", "!", "?")) else 0.75 if chunk.endswith(("，", ",", "、")) else 1.0
                samples.append(np.zeros(int(self.sample_rate * pause_seconds * factor), dtype=np.float32))
            if progress:
                progress(index, len(chunks))
        joined = np.concatenate(samples)
        if np.max(np.abs(joined)) < 1e-5:
            raise MediaGenerationError(
                "AUDIO_SYNTHESIS_EMPTY", "TTS 返回静音，未生成空壳 MP3；请检查文本与本地语音后端", "speech_synthesis",
            )
        normalized, _ = MediaEncoder.normalize_audio(joined, target_rms=0.08)
        return normalized, self.sample_rate

    @staticmethod
    def _chunks(text: str, max_chars: int = 96) -> list[str]:
        text = re.sub(r"[ \t]+", " ", text).strip()
        if not text:
            return []
        parts = [part.strip() for part in re.split(r"(?<=[。！？!?；;])\s*|\n+", text) if part.strip()]
        chunks: list[str] = []
        current = ""
        for part in parts:
            while len(part) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                cut = max_chars
                for separator in ("，", ",", "、", " "):
                    position = part.rfind(separator, 0, max_chars)
                    if position >= max_chars // 2:
                        cut = position + 1
                        break
                chunks.append(part[:cut].strip())
                part = part[cut:].lstrip()
            if current and len(current) + len(part) > max_chars:
                chunks.append(current)
                current = ""
            current += part
        if current:
            chunks.append(current)
        return chunks

    def unload(self) -> None:
        self.tts = None
