from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from decision.semantic_policy import SemanticPolicy
from models.generative import GenerationResponse
from multimodal.encoder import MediaEncoder
from multimodal.errors import MediaGenerationError
from multimodal.hub import SpecialistModelHub
from multimodal.imagegen import StableDiffusionImageGenerator
from multimodal.pixelart import PixelArtProcessor
from multimodal.score_music import ScoreMusicProducer
from multimodal.singing import TextToSongProducer
from multimodal.studio import MediaStudio
from perception.semantic import SemanticAnalysis


class FakeSynth:
    def __init__(self):
        self.sample_rate = 22050

    def synthesize(self, text, speed=1.0, pause_seconds=0.1):
        time = np.arange(int(self.sample_rate * 0.45), dtype=np.float32) / self.sample_rate
        return 0.15 * np.sin(2 * np.pi * 220 * time).astype(np.float32), self.sample_rate


class PixelProductionTests(unittest.TestCase):
    def test_palette_blocks_and_exact_output_dimensions(self) -> None:
        source = Image.fromarray(np.random.default_rng(3).integers(0, 256, (448, 768, 3), dtype=np.uint8))
        result = PixelArtProcessor(palette=16, block_size=4).process_image(source)
        self.assertEqual(result.size, (768, 448))
        colors = result.getcolors(maxcolors=768 * 448)
        self.assertLessEqual(len(colors), 16)
        pixels = np.asarray(result)
        self.assertTrue(np.all(pixels[:4, :4] == pixels[0, 0]))

    def test_diffusion_output_is_really_quantized(self) -> None:
        class Pipeline:
            tokenizer = None
            def __call__(self, **kwargs):
                image = Image.fromarray(np.random.default_rng(5).integers(0, 256, (256, 256, 3), dtype=np.uint8))
                return SimpleNamespace(images=[image])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pixel.png"
            generator = StableDiffusionImageGenerator("unused")
            generator.pipeline = Pipeline()
            generator.generate("a dancer", path, width=256, height=256, steps=1)
            with Image.open(path) as image:
                self.assertEqual(image.size, (256, 256))
                self.assertLessEqual(len(image.getcolors(maxcolors=256 * 256)), 24)

    def test_pixel_interpolation_does_not_blend_colors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            red = np.full((64, 64, 3), (255, 0, 0), dtype=np.uint8)
            blue = np.full((64, 64, 3), (0, 0, 255), dtype=np.uint8)
            path = root / "colors.mp4"
            MediaEncoder.write_mp4_frames([red, blue], path, 2, 2)
            result = MediaEncoder.interpolate_mp4(path, 8, preserve_pixels=True)
            self.assertEqual(result["backend"], "nearest_pixel_frame")
            for frame in MediaEncoder.read_mp4_frames([path]):
                red_mean = float(frame[:, :, 0].mean())
                blue_mean = float(frame[:, :, 2].mean())
                self.assertTrue((red_mean > 200 and blue_mean < 60) or (blue_mean > 200 and red_mean < 60))


class ScoreAndSongTests(unittest.TestCase):
    def test_score_has_editable_tracks_real_stems_and_stereo_mix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = ScoreMusicProducer().compose("古风音乐", 2.0, output_directory=root / "music")
            self.assertEqual(result["production"], "editable_multitrack_score_synthesis")
            self.assertEqual(len(result["score"]["tracks"]), 4)
            self.assertGreater(len(result["score"]["tracks"][0]["notes"]), 0)
            self.assertEqual(result["samples"].shape, (88200, 2))
            self.assertGreater(float(np.sqrt(np.mean(result["samples"] ** 2))), 0.02)
            self.assertTrue(Path(result["score_path"]).is_file())
            for stem in result["stems"]:
                self.assertTrue(Path(stem["path"]).is_file())
                self.assertGreater(Path(stem["path"]).stat().st_size, 1000)
            MediaEncoder.write_mp3(result["samples"], result["sample_rate"], root / "music.mp3")
            media = MediaEncoder.probe(root / "music.mp3")
            self.assertEqual(media["streams"][0]["channels"], 2)

    def test_tts_is_transformed_into_a_vocal_score(self) -> None:
        waveform, rate, score = TextToSongProducer(FakeSynth()).render("山有木兮木有枝")
        self.assertEqual(rate, 22050)
        self.assertGreater(len(waveform), rate)
        self.assertTrue(np.isfinite(waveform).all())
        self.assertEqual(score["phrases"][0]["text"], "山有木兮木有枝")
        self.assertIn(score["phrases"][0]["target_midi"], TextToSongProducer.SCALE)
        self.assertEqual(score["backend"], "local_tts_pitch_time_reshaping")

    def test_song_writes_lyrics_vocal_and_instrument_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            synth = FakeSynth()
            studio = MediaStudio(
                SpecialistModelHub(lambda: False, lambda: None),
                lambda: SimpleNamespace(generate=lambda request: GenerationResponse("青山依旧\n流水悠长", "fake")),
                "image", "tts", data_directory=root / "data/media",
            )
            studio.tts_loader = lambda: synth
            path = root / "song.mp3"
            result = studio.generate_song("青山", path)
            self.assertEqual(result["backend"], "hybrid_tts_score")
            self.assertFalse(result["neural_singing_model_used"])
            for key in ("lyrics_path", "vocal_score_path", "score_path"):
                self.assertTrue(Path(result[key]).is_file(), key)
            self.assertEqual(Path(result["lyrics_path"]).read_text(encoding="utf-8"), "青山依旧\n流水悠长")
            self.assertEqual(len(result["stems"]), 5)
            samples, _ = MediaEncoder.read_audio(path)
            self.assertGreater(float(np.sqrt(np.mean(samples ** 2))), 0.001)
            with self.assertRaises(MediaGenerationError):
                studio.generate_song("青山", root / "neural.mp3", backend="neural")

    def test_media_output_does_not_invent_audio(self) -> None:
        from agent.core import LocalAgent
        from agent.types import StepRecord, TaskResult, TaskStatus, ToolResult
        result = TaskResult("task", "生成一个舞蹈视频", TaskStatus.SUCCESS, "")
        result.steps = [StepRecord(
            "step_1", "video_generate", {},
            attempts=[ToolResult.ok({"formatted": "已生成静音 MP4：pixel_dance.mp4"})],
        )]
        output = LocalAgent._media_output_text(result, "视频包含背景音乐")
        self.assertIn("静音", output)
        self.assertNotIn("背景音乐", output)

    def test_song_routing_and_explicit_lyrics(self) -> None:
        policy = SemanticPolicy({})
        route = policy.route(SemanticAnalysis(
            "唱一首关于雨的歌", "creative", 0.96, creative_kind="lyrics",
        ), ["song_generate"])
        self.assertEqual(route.intent, "tool:song_generate")
        normalized = policy._normalize_arguments(
            "song_generate", "song_generate", {"prompt": "唱一句‘山有木兮木有枝’"},
        )
        self.assertEqual(normalized["lyrics"], "山有木兮木有枝")
        self.assertIsNone(policy.explicit_media_tool("怎么唱歌"))


if __name__ == "__main__":
    unittest.main()
