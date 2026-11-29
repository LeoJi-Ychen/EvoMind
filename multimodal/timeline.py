from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from multimodal.encoder import MediaEncoder


class TimelineMixer:
    @staticmethod
    def mix(
        tracks: list[dict[str, Any]], destination: str | Path, duration_seconds: float,
        background: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not 0.01 <= duration_seconds <= 7200:
            raise ValueError("音轨时间轴时长必须位于 0.01 到 7200 秒")
        rate = 44100
        voice = np.zeros(int(np.ceil(duration_seconds * rate)), dtype=np.float32)
        records = []
        for track in tracks:
            path = track.get("audio_path")
            if not path:
                continue
            start = float(track.get("start_seconds", 0.0))
            if start < 0 or start >= duration_seconds:
                raise ValueError(f"分场音频起点超出时间轴：{start}")
            samples, _ = MediaEncoder.read_audio(path, rate)
            source_duration = len(samples) / rate
            offset = int(round(start * rate))
            count = min(len(samples), len(voice) - offset)
            if count <= 0:
                raise ValueError(f"分场音频没有可写入的采样：{path}")
            voice[offset:offset + count] += samples[:count]
            trimmed = count < len(samples)
            if trimmed:
                fade = min(int(rate * 0.02), count)
                if fade:
                    voice[offset + count - fade:offset + count] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            records.append({
                "scene_id": track.get("scene_id"), "audio_path": str(path),
                "start_seconds": start, "written_duration_seconds": count / rate,
                "source_duration_seconds": source_duration, "trimmed": trimmed,
            })
        if background is not None:
            music = np.asarray(background["samples"], dtype=np.float32)
            source_rate = int(background["sample_rate"])
            if source_rate != rate:
                positions = np.arange(len(voice)) * source_rate / rate
                music = np.interp(positions, np.arange(len(music)), music).astype(np.float32)
            count = min(len(voice), len(music))
            voice[:count] += music[:count] * 0.28
        peak = float(np.max(np.abs(voice))) if voice.size else 0.0
        if peak > 0.98:
            voice *= 0.98 / peak
        media = MediaEncoder.write_mp3(voice, rate, destination)
        return {
            **media, "alignment": "per_scene_audio_timeline", "tracks": records,
            "background": "procedural_audio" if background is not None else None,
        }
