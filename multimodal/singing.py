from __future__ import annotations

import math
import re
from typing import Any, Callable

import numpy as np

from multimodal.audio import MeloTTSSynthesizer
from multimodal.encoder import MediaEncoder


class TextToSongProducer:
    SCALE = (50, 52, 54, 57, 59, 62, 64, 66, 69)

    def __init__(self, synthesizer: MeloTTSSynthesizer) -> None:
        self.synthesizer = synthesizer

    @staticmethod
    def phrases(text: str) -> list[str]:
        phrases = []
        for line in text.splitlines():
            line = re.sub(r"^\s*(?:[#*\-]+\s*)?(?:主歌|副歌|verse|chorus|歌词|title)\s*[:：]?\s*$", "", line, flags=re.IGNORECASE)
            if line.strip():
                phrases.extend(MeloTTSSynthesizer._chunks(line.strip(), max_chars=40))
        return phrases

    @staticmethod
    def _source_midi(samples: np.ndarray, rate: int) -> float:
        import librosa
        frequencies = librosa.yin(samples, fmin=75, fmax=500, sr=rate, frame_length=2048)
        finite = frequencies[np.isfinite(frequencies) & (frequencies > 0)]
        if not finite.size:
            return 60.0
        midi = 69 + 12 * math.log2(float(np.median(finite)) / 440)
        return float(np.clip(midi, 45, 76))

    def render(
        self, lyrics: str, progress: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        phrases = self.phrases(lyrics)
        if not phrases:
            raise ValueError("没有可用于演唱的歌词")
        rendered = []
        records = []
        cursor = 0.0
        rate = self.synthesizer.sample_rate
        beat = 60 / 86
        for index, phrase in enumerate(phrases):
            samples, _ = self.synthesizer.synthesize(phrase, speed=1.0, pause_seconds=0.08)
            source_midi = self._source_midi(samples, rate)
            nearest = min(range(len(self.SCALE)), key=lambda note: abs(self.SCALE[note] - source_midi))
            target_midi = self.SCALE[(nearest + index) % len(self.SCALE)]
            target_seconds = beat * (2 if len(phrase) <= 10 else 3)
            import librosa
            stretched = librosa.effects.time_stretch(samples, rate=len(samples) / rate / target_seconds)
            shifted = librosa.effects.pitch_shift(
                stretched, sr=rate, n_steps=target_midi - source_midi,
            )
            count = max(1, int(target_seconds * rate))
            if len(shifted) < count:
                shifted = np.pad(shifted, (0, count - len(shifted)))
            shifted, _ = MediaEncoder.normalize_audio(shifted[:count], target_rms=0.085)
            rendered.append(shifted)
            records.append({
                "index": index + 1, "text": phrase, "start_seconds": cursor,
                "duration_seconds": target_seconds, "source_midi_estimate": source_midi,
                "target_midi": target_midi, "semitone_shift": target_midi - source_midi,
            })
            cursor += target_seconds + 0.12
            if progress:
                progress(index + 1, len(phrases))
        gap = np.zeros(int(rate * 0.12), dtype=np.float32)
        vocal = []
        for index, samples in enumerate(rendered):
            vocal.append(samples)
            if index < len(rendered) - 1:
                vocal.append(gap)
        waveform = np.concatenate(vocal).astype(np.float32)
        score = {
            "format": "evomind-vocal-score-v1", "backend": "local_tts_pitch_time_reshaping",
            "sample_rate": rate, "phrases": records, "duration_seconds": len(waveform) / rate,
            "notice": "TTS 音高与时间重塑，不是专门神经歌声模型或自然人声录音。",
        }
        return waveform, rate, score
