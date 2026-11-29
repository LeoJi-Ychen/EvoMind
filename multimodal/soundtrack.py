from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


class SoundtrackComposer:
    MUSIC_TOKENS = ("音乐", "配乐", "背景音乐", "爵士", "古风", "国风", "music", "jazz", "soundtrack", "score", "melody", "chinese", "guofeng")
    SOUND_TOKENS = ("音效", "叫声", "撞击", "sound effect", "sfx", "bounce", "cluck")

    @classmethod
    def compose(
        cls, prompt: str, duration_seconds: float, sample_rate: int = 44100,
        output_directory: str | Path | None = None,
    ) -> dict[str, Any] | None:
        lowered = prompt.casefold()
        if not any(token in lowered for token in (*cls.MUSIC_TOKENS, *cls.SOUND_TOKENS)):
            return None
        duration = max(0.2, min(float(duration_seconds), 7200.0))
        count = max(1, int(duration * sample_rate))
        samples = np.zeros(count, dtype=np.float32)
        events = []
        composition = None
        if any(token in lowered for token in cls.MUSIC_TOKENS):
            from multimodal.score_music import ScoreMusicProducer
            composition = ScoreMusicProducer().compose(prompt, duration, sample_rate, output_directory)
            samples = composition["samples"]
            events.extend(composition["events"])
        if any(token in lowered for token in ("篮球", "basketball", "运球", "撞击", "bounce")):
            for start in np.arange(0.45, duration, 0.9):
                cls._add(samples, cls._bounce(sample_rate), start, sample_rate)
                events.append({"type": "synthetic_basketball_bounce", "start_seconds": round(float(start), 3)})
        if any(token in lowered for token in ("鸡叫", "鸡鸣", "cluck", "rooster sound")):
            for start in (0.8, 3.6, 7.2, 12.0, 18.0, 25.0):
                if start < duration:
                    cls._add(samples, cls._chirp(sample_rate), start, sample_rate)
                    events.append({"type": "synthetic_short_chirp_not_animal_recording", "start_seconds": start})
        from multimodal.encoder import MediaEncoder
        samples, loudness = MediaEncoder.normalize_audio(samples, target_rms=0.11)
        seed = int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:4], "little")
        return {
            "samples": samples, "sample_rate": sample_rate, "events": events,
            "production": composition["production"] if composition else "procedural_sound_effects",
            "score": composition["score"] if composition else None,
            "score_path": composition["score_path"] if composition else None,
            "stems": composition["stems"] if composition else [],
            "seed": seed, "loudness": loudness,
            "notice": "分轨谱子由合成乐器演奏并混音，包含旋律、和声、低音与节奏；不是自然录音、真实乐器采样或神经网络音乐模型输出。",
        }

    @staticmethod
    def _add(destination: np.ndarray, source: np.ndarray, start_seconds: float, rate: int) -> None:
        start = int(start_seconds * rate)
        if start >= len(destination):
            return
        end = min(len(destination), start + len(source))
        waveform = source[: end - start]
        if destination.ndim == 2 and waveform.ndim == 1:
            waveform = waveform[:, None]
        destination[start:end] += waveform

    @classmethod
    def _add_music(cls, samples: np.ndarray, rate: int, style: str) -> int:
        bpm = {"jazz": 112, "ambient": 66, "chinese": 86}[style]
        beat = 60.0 / bpm
        progression = {
            "jazz": [(48, 52, 55, 59), (45, 48, 52, 55), (50, 53, 57, 60), (43, 47, 50, 53)],
            "ambient": [(48, 52, 55), (45, 48, 52), (50, 53, 57), (43, 47, 50)],
            "chinese": [(50, 54, 57, 62), (47, 50, 54, 59), (45, 50, 54, 57), (48, 52, 55, 60)],
        }[style]
        motif = (0, 2, 4, 7, 4, 2, 1, 2)
        duration = len(samples) / rate
        for index in range(int(duration / beat) + 1):
            start = index * beat
            chord = progression[(index // 4) % len(progression)]
            step = index % 4
            if step in {0, 2} or style == "jazz":
                cls._add(samples, cls._note(cls._hz(chord[0] - 12), beat * 0.9, rate, 0.10, "bass"), start, rate)
            if style == "ambient":
                if step == 0:
                    for note in chord:
                        cls._add(samples, cls._note(cls._hz(note + 12), beat * 3.8, rate, 0.045, "pad"), start, rate)
            else:
                for offset, note in enumerate(chord):
                    timbre = "pluck" if style == "chinese" else "keys"
                    cls._add(samples, cls._note(cls._hz(note + 12), beat * 0.82, rate, 0.055, timbre), start + offset * beat * 0.12, rate)
            if index % 2 == 0:
                interval = motif[(index // 2) % len(motif)]
                note = chord[0] + 24 + interval
                cls._add(samples, cls._note(cls._hz(note), beat * 1.55, rate, 0.075, "lead"), start + beat * 0.08, rate)
            if style != "ambient":
                if step in {0, 2}:
                    cls._add(samples, cls._kick(rate), start, rate)
                if step in {1, 3}:
                    cls._add(samples, cls._snare(rate), start, rate)
                cls._add(samples, cls._hat(rate), start, rate)
                cls._add(samples, cls._hat(rate), start + beat * 0.5, rate)
        return bpm

    @staticmethod
    def _hz(note: int) -> float:
        return 2 ** ((note - 69) / 12) * 440

    @staticmethod
    def _note(frequency: float, duration: float, rate: int, amplitude: float, timbre: str = "keys") -> np.ndarray:
        count = max(1, int(duration * rate))
        time = np.arange(count, dtype=np.float32) / rate
        phase = 2 * np.pi * frequency * time
        if timbre == "bass":
            tone = np.sin(phase) + 0.18 * np.sin(2 * phase)
            envelope = np.minimum(time * 70, 1.0) * np.exp(-time * 2.5)
        elif timbre == "pad":
            tone = 0.6 * np.sin(phase * 0.998) + 0.4 * np.sin(phase * 1.002)
            envelope = np.minimum(time * 4, 1.0) * np.minimum((duration - time) * 4, 1.0) * np.exp(-time * 0.7)
        elif timbre == "pluck":
            tone = np.sin(phase) + 0.48 * np.sin(2 * phase) + 0.22 * np.sin(3 * phase) + 0.1 * np.sin(4 * phase)
            envelope = np.minimum(time * 140, 1.0) * np.exp(-time * 8.0)
        elif timbre == "lead":
            tone = np.sin(phase + 0.004 * np.sin(2 * np.pi * 5 * time)) + 0.22 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)
            envelope = np.minimum(time * 65, 1.0) * np.exp(-time * 3.6)
        else:
            tone = np.sin(phase) + 0.32 * np.sin(2 * phase) + 0.14 * np.sin(3 * phase) + 0.07 * np.sin(4 * phase)
            envelope = np.minimum(time * 90, 1.0) * np.exp(-time * 4.5)
        release = np.minimum(np.maximum(duration - time, 0.0) * 35, 1.0)
        return (amplitude * envelope * release * tone).astype(np.float32)

    @staticmethod
    def _kick(rate: int) -> np.ndarray:
        time = np.arange(int(rate * 0.18), dtype=np.float32) / rate
        phase = 2 * np.pi * (82 * time - 42 * time * time)
        return (0.20 * np.sin(phase) * np.exp(-time * 23)).astype(np.float32)

    @staticmethod
    def _snare(rate: int) -> np.ndarray:
        time = np.arange(int(rate * 0.14), dtype=np.float32) / rate
        noise = np.random.default_rng(19).normal(0, 1, len(time))
        high = np.concatenate(([0.0], np.diff(noise)))
        return (0.045 * high * np.exp(-time * 28) + 0.035 * np.sin(2 * np.pi * 175 * time) * np.exp(-time * 24)).astype(np.float32)

    @staticmethod
    def _hat(rate: int) -> np.ndarray:
        time = np.arange(int(rate * 0.055), dtype=np.float32) / rate
        noise = np.random.default_rng(23).normal(0, 1, len(time))
        high = np.concatenate(([0.0], np.diff(noise)))
        return (0.025 * high * np.exp(-time * 70)).astype(np.float32)

    @staticmethod
    def _bounce(rate: int) -> np.ndarray:
        time = np.arange(int(rate * 0.16), dtype=np.float32) / rate
        return (0.22 * np.sin(2 * np.pi * 105 * time) * np.exp(-time * 24) + 0.025 * np.random.default_rng(8).normal(0, 1, len(time)) * np.exp(-time * 40)).astype(np.float32)

    @staticmethod
    def _chirp(rate: int) -> np.ndarray:
        time = np.arange(int(rate * 0.22), dtype=np.float32) / rate
        phase = 2 * np.pi * (850 * time + 500 * time * time)
        envelope = np.sin(np.pi * time / time[-1]) ** 2
        return (0.09 * envelope * (np.sin(phase) + 0.35 * np.sin(2.03 * phase))).astype(np.float32)
