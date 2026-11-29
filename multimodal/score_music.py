from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from multimodal.encoder import MediaEncoder


class ScoreMusicProducer:
    PARTIALS = {
        "pluck": ((1.0, 1.0), (2.0, 0.42), (3.0, 0.19), (4.0, 0.08)),
        "bell": ((1.0, 1.0), (2.01, 0.42), (2.76, 0.20), (4.07, 0.08)),
        "pad": ((1.0, 0.85), (2.0, 0.22), (3.0, 0.10)),
        "bass": ((1.0, 1.0), (2.0, 0.16), (3.0, 0.05)),
        "lead": ((1.0, 1.0), (2.0, 0.13), (3.0, 0.05)),
        "keys": ((1.0, 1.0), (2.0, 0.30), (3.0, 0.10)),
    }

    @staticmethod
    def hz(note: int) -> float:
        return 2 ** ((note - 69) / 12) * 440

    @classmethod
    def note(cls, instrument: str, midi: int, seconds: float, rate: int, velocity: float) -> np.ndarray:
        if instrument == "percussion":
            return np.zeros(max(1, int(seconds * rate)), dtype=np.float32)
        frequency = cls.hz(midi)
        time = np.arange(max(1, int(seconds * rate)), dtype=np.float32) / rate
        signal = np.zeros_like(time)
        for multiple, amplitude in cls.PARTIALS[instrument]:
            signal += amplitude * np.sin(2 * np.pi * frequency * multiple * time)
        if instrument == "pad":
            signal += 0.18 * np.sin(2 * np.pi * frequency * 1.003 * time)
            attack = np.minimum(time / 0.18, 1.0)
            envelope = attack * np.exp(-time * 0.65)
        elif instrument == "bell":
            envelope = np.minimum(time / 0.006, 1.0) * np.exp(-time * 3.2)
        elif instrument == "pluck":
            envelope = np.minimum(time / 0.008, 1.0) * np.exp(-time * 5.5)
        elif instrument == "bass":
            envelope = np.minimum(time / 0.008, 1.0) * np.exp(-time * 2.4)
        elif instrument == "lead":
            signal = signal * (1 + 0.012 * np.sin(2 * np.pi * 5.2 * time))
            envelope = np.minimum(time / 0.07, 1.0) * np.exp(-time * 1.7)
        else:
            envelope = np.minimum(time / 0.009, 1.0) * np.exp(-time * 3.8)
        release = np.minimum(np.maximum(seconds - time, 0) * 24, 1.0)
        return (signal * envelope * release * velocity * 0.38).astype(np.float32)

    @staticmethod
    def percussion(kind: str, rate: int, seed: int) -> np.ndarray:
        if kind == "kick":
            time = np.arange(int(rate * 0.18), dtype=np.float32) / rate
            phase = 2 * np.pi * (88 * time - 48 * time * time)
            return (0.42 * np.sin(phase) * np.exp(-time * 21)).astype(np.float32)
        if kind == "snare":
            time = np.arange(int(rate * 0.16), dtype=np.float32) / rate
            noise = np.random.default_rng(seed).normal(0, 1, len(time))
            high = np.concatenate(([0.0], np.diff(noise)))
            return (0.11 * high * np.exp(-time * 25) + 0.055 * np.sin(2 * np.pi * 170 * time) * np.exp(-time * 22)).astype(np.float32)
        time = np.arange(int(rate * 0.055), dtype=np.float32) / rate
        noise = np.random.default_rng(seed).normal(0, 1, len(time))
        high = np.concatenate(([0.0], np.diff(noise)))
        return (0.055 * high * np.exp(-time * 65)).astype(np.float32)

    @staticmethod
    def _add(destination: np.ndarray, source: np.ndarray, start_seconds: float, rate: int) -> None:
        start = int(start_seconds * rate)
        if start >= len(destination):
            return
        end = min(len(destination), start + len(source))
        destination[start:end] += source[:end - start]

    def compose(
        self, prompt: str, duration_seconds: float, sample_rate: int = 44100,
        output_directory: str | Path | None = None,
    ) -> dict[str, Any]:
        lowered = prompt.casefold()
        if any(token in lowered for token in ("古风", "国风", "传统", "chinese", "guofeng", "traditional")):
            style = "chinese"
        else:
            style = "jazz" if "爵士" in lowered or "jazz" in lowered else "ambient"
        bpm = {"chinese": 86, "jazz": 112, "ambient": 66}[style]
        beat = 60.0 / bpm
        duration = max(0.5, min(float(duration_seconds), 300.0))
        bars = max(1, math.ceil(duration / (4 * beat)))
        progression = {
            "chinese": [(50, 54, 57, 62), (47, 50, 54, 59), (45, 50, 54, 57), (48, 52, 55, 60)],
            "jazz": [(48, 52, 55, 59), (45, 48, 52, 55), (50, 53, 57, 60), (43, 47, 50, 53)],
            "ambient": [(48, 52, 55), (45, 48, 52), (50, 53, 57), (43, 47, 50)],
        }[style]
        melody_instrument = "pluck" if style == "chinese" else "lead"
        tracks = [
            {"id": "melody", "role": "melody", "instrument": melody_instrument, "pan": 0.24, "notes": []},
            {"id": "harmony", "role": "harmony", "instrument": "pad", "pan": -0.26, "notes": []},
            {"id": "bass", "role": "bass", "instrument": "bass", "pan": 0.0, "notes": []},
            {"id": "rhythm", "role": "rhythm", "instrument": "percussion", "pan": 0.08, "notes": []},
        ]
        motif = (0, 2, 4, 7, 4, 2, 1, 2)
        for bar in range(bars):
            chord = progression[bar % len(progression)]
            for step in range(4):
                start = (bar * 4 + step) * beat
                if start >= duration:
                    continue
                if step % 2 == 0 or style == "jazz":
                    tracks[2]["notes"].append({
                        "start": start, "duration": beat * 0.92, "midi": chord[0] - 12, "velocity": 0.78,
                    })
                if step % 2 == 0:
                    interval = motif[(bar * 2 + step // 2) % len(motif)]
                    tracks[0]["notes"].append({
                        "start": start + beat * 0.06, "duration": beat * 1.45,
                        "midi": chord[0] + 24 + interval, "velocity": 0.72,
                    })
                for offset, note in enumerate(chord):
                    tracks[1]["notes"].append({
                        "start": start + offset * beat * 0.08,
                        "duration": beat * (3.4 if style == "ambient" else 0.86),
                        "midi": note + 12, "velocity": 0.38 if style == "ambient" else 0.30,
                    })
                if style != "ambient":
                    if step in {0, 2}:
                        tracks[3]["notes"].append({"start": start, "duration": 0.18, "kind": "kick", "velocity": 0.82})
                    if step in {1, 3}:
                        tracks[3]["notes"].append({"start": start, "duration": 0.16, "kind": "snare", "velocity": 0.60})
                    tracks[3]["notes"].append({"start": start, "duration": 0.055, "kind": "hat", "velocity": 0.48})
                    tracks[3]["notes"].append({"start": start + beat / 2, "duration": 0.055, "kind": "hat", "velocity": 0.32})
        count = max(1, int(duration * sample_rate))
        mixed = np.zeros((count, 2), dtype=np.float32)
        rendered_stems = []
        output = Path(output_directory) if output_directory is not None else None
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
        for track_index, track in enumerate(tracks):
            samples = np.zeros(count, dtype=np.float32)
            for note_index, note in enumerate(track["notes"]):
                if track["instrument"] == "percussion":
                    waveform = self.percussion(note["kind"], sample_rate, track_index * 1000 + note_index) * note["velocity"]
                else:
                    waveform = self.note(
                        track["instrument"], note["midi"], note["duration"], sample_rate, note["velocity"],
                    )
                self._add(samples, waveform, note["start"], sample_rate)
            pan = track["pan"]
            mixed[:, 0] += samples * math.sqrt((1 - pan) / 2) * 0.72
            mixed[:, 1] += samples * math.sqrt((1 + pan) / 2) * 0.72
            record = {key: value for key, value in track.items() if key != "notes"}
            if output is not None:
                path = output / f"{track['id']}_{track['instrument']}.wav"
                sf.write(path, samples, sample_rate, subtype="PCM_16")
                record["path"] = str(path)
            record["note_count"] = len(track["notes"])
            rendered_stems.append(record)
        for delay_seconds, gain in ((0.11, 0.08), (0.19, 0.05)):
            delay = int(delay_seconds * sample_rate)
            if delay < count:
                mixed[delay:] += mixed[:-delay] * gain
        fade_in = min(int(sample_rate * 0.025), count)
        fade_out = min(int(sample_rate * 0.16), count)
        mixed[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)[:, None]
        mixed[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)[:, None]
        mixed, loudness = MediaEncoder.normalize_audio(mixed, target_rms=0.11)
        score = {
            "format": "evomind-score-v1", "prompt": prompt, "style": style,
            "bpm": bpm, "duration_seconds": duration, "sample_rate": sample_rate,
            "tracks": tracks, "stems": rendered_stems,
        }
        score_path = None
        if output is not None:
            score_path = output / "score.json"
            score_path.write_text(json.dumps(score, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "samples": mixed, "sample_rate": sample_rate, "score": score,
            "score_path": str(score_path) if score_path else None, "stems": rendered_stems,
            "production": "editable_multitrack_score_synthesis",
            "events": [{"type": "multitrack_score", "style": style, "bpm": bpm, "parts": ["melody", "harmony", "bass", "rhythm"]}],
            "loudness": loudness,
            "notice": "分轨谱子由合成乐器演奏并混音；不是自然乐器录音或神经网络音乐模型输出。",
        }
