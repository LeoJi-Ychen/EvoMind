from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from multimodal.audio import MeloTTSSynthesizer
from multimodal.encoder import MediaEncoder
from multimodal.narrative import NarrativeResult, NarrativeWriter


class NarrativeAudioProducer:
    def __init__(
        self, writer: NarrativeWriter, synthesizer: MeloTTSSynthesizer,
        prosody_provider: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self.writer = writer
        self.synthesizer = synthesizer
        self.prosody_provider = prosody_provider

    def produce(
        self,
        instruction: str,
        destination: str | Path,
        scene_count: int = 4,
        language: str | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        result = self.writer.write(instruction, scene_count, language, progress=progress)
        return self.produce_from_result(result, destination, progress=progress)

    def produce_from_result(
        self, result: NarrativeResult, destination: str | Path, progress: Callable[[str], None] | None = None
    ) -> dict[str, Any]:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        sample_rate = self.synthesizer.sample_rate
        all_samples = []
        chapters = []
        cursor = 0
        for index, scene in enumerate(result.scenes, 1):
            if progress:
                progress(f"合成章节音频 {index}/{len(result.scenes)}：{scene.card.title}")
            prosody = self.prosody_provider(scene.text) if self.prosody_provider else {
                "label": "default", "speed": 1.0, "pause_seconds": 0.18,
            }
            changed_prosody = (
                prosody.get("backend") not in {None, "default_tts", "default_tts_fallback"}
                or prosody.get("speed", 1.0) != 1.0 or prosody.get("pause_seconds", 0.18) != 0.18
            )
            if changed_prosody:
                samples, rate = self.synthesizer.synthesize(
                    scene.text, speed=float(prosody.get("speed", 1.0)),
                    pause_seconds=float(prosody.get("pause_seconds", 0.18)),
                )
            else:
                samples, rate = self.synthesizer.synthesize(scene.text)
            if rate != sample_rate:
                raise ValueError("分场音频采样率不一致")
            start = cursor / sample_rate
            all_samples.append(samples)
            cursor += len(samples)
            pause = np.zeros(int(sample_rate * 0.35), dtype=np.float32)
            all_samples.append(pause)
            cursor += len(pause)
            chapters.append({
                "scene_id": scene.card.scene_id, "title": scene.card.title,
                "start_seconds": round(start, 3), "end_seconds": round(cursor / sample_rate, 3),
                "location": scene.card.location, "characters": scene.card.characters,
                "state": scene.state, "text": scene.text, "prosody_plan": prosody,
            })
        if not all_samples:
            raise ValueError("没有可合成的分场音频")
        media = MediaEncoder.write_mp3(np.concatenate(all_samples), sample_rate, path)
        chapter_path = path.with_suffix(".chapters.json")
        chapter_path.write_text(json.dumps({
            "plan": result.plan.to_dict(), "final_review": result.final_review,
            "chapters": chapters, "production": "shared_narrative_bible_scene_audio",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        media.update({
            "chapters_path": str(chapter_path), "scene_count": len(chapters),
            "narrative": result.to_dict(), "production": "shared_narrative_bible_scene_audio",
            "notice": "使用同一剧本圣经和分场正文合成；当前音色模型不保证每个角色拥有独立音色。",
        })
        return media
