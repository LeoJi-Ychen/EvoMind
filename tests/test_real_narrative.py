from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from models.local_server import LlamaServerSettings, LocalLlamaServerModel
from multimodal.audio import MeloTTSSynthesizer
from multimodal.narrative import NarrativeWriter
from multimodal.narrative_audio import NarrativeAudioProducer


ROOT = Path(__file__).resolve().parents[1]
RUN_REAL = os.environ.get("LOCALAI_RUN_REAL_MODEL_TESTS") == "1"


@unittest.skipUnless(RUN_REAL, "需要显式启用真实叙事模型测试")
class RealNarrativeTests(unittest.TestCase):
    def load_model(self) -> LocalLlamaServerModel:
        model = LocalLlamaServerModel(LlamaServerSettings(
            ROOT / "checkpoints" / "llama-b12803" / "llama-server.exe",
            ROOT / "checkpoints" / "Qwen3-8B-GGUF" / "Qwen3-8B-Q4_K_M.gguf",
            context_size=4096, gpu_layers=-1, threads=8,
        ))
        model.initialize()
        model.load()
        return model

    def test_chinese_narrative_and_audio_book(self) -> None:
        model = self.load_model()
        try:
            result = NarrativeWriter(model, scene_max_tokens=500).write(
                "工程师林岚在曙光城修复能源核心，第二天城市停电，林岚必须查明原因并恢复能源",
                scene_count=2, language="zh",
            )
            self.assertEqual(len(result.plan.scenes), 2)
            self.assertIn("林岚", result.text)
            self.assertIn("曙光城", result.text)
            synthesizer = MeloTTSSynthesizer(ROOT / "checkpoints" / "vits-melo-tts-zh_en").load()
            try:
                producer = NarrativeAudioProducer(NarrativeWriter(model, scene_max_tokens=500), synthesizer)
                with tempfile.TemporaryDirectory() as temporary:
                    media = producer.produce_from_result(result, Path(temporary) / "story.mp3")
                    self.assertEqual(media["scene_count"], 2)
                    self.assertGreater(media["duration_seconds"], 0.2)
                    chapters = json.loads(Path(media["chapters_path"]).read_text(encoding="utf-8"))["chapters"]
                    self.assertEqual(len(chapters), 2)
                    self.assertIn("林岚", chapters[0]["text"])
            finally:
                synthesizer.unload()
        finally:
            model.unload()

    def test_english_narrative(self) -> None:
        model = self.load_model()
        try:
            result = NarrativeWriter(model, scene_max_tokens=500).write(
                "Engineer Mira must repair the energy tower in Neo Harbor after a citywide blackout",
                scene_count=2, language="en",
            )
            self.assertEqual(len(result.plan.scenes), 2)
            self.assertIn("Mira", result.text)
            self.assertIn("Neo Harbor", result.text)
        finally:
            model.unload()


if __name__ == "__main__":
    unittest.main()
