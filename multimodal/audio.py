from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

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

    def synthesize(self, text: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        if self.tts is None:
            raise RuntimeError("语音合成模型未加载")
        chunks = self._chunks(text)
        if not chunks:
            raise ValueError("语音文本不能为空")
        samples = []
        for chunk in chunks:
            audio = self.tts.generate(chunk, sid=0, speed=speed)
            samples.append(np.asarray(audio.samples, dtype=np.float32))
            pause = np.zeros(int(self.sample_rate * 0.18), dtype=np.float32)
            samples.append(pause)
        return np.concatenate(samples), self.sample_rate

    @staticmethod
    def _chunks(text: str, max_chars: int = 180) -> list[str]:
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return []
        parts = re.split(r"(?<=[。！？!?；;])\s*", text)
        chunks: list[str] = []
        current = ""
        for part in parts:
            if len(current) + len(part) > max_chars and current:
                chunks.append(current)
                current = ""
            while len(part) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(part[:max_chars])
                part = part[max_chars:]
            current += part
        if current:
            chunks.append(current)
        return chunks

    def unload(self) -> None:
        self.tts = None
