from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from multimodal.encoder import MediaEncoder
from multimodal.pixelart import PixelArtProcessor
from decision.semantic_policy import SemanticPolicy
from multimodal.native_video import NativeVideoBackend
from multimodal.parameters import parse_duration
from multimodal.studio import MediaStudio
from multimodal.style import infer_style
from multimodal.hub import SpecialistModelHub
from tests.test_v15_drama import FakeEncoder
from tools.media_tools import ImageGenerateTool, VideoGenerateTool
from tools.base import ToolContext
from tools.security import PathPolicy


class FlexibleInputTests(unittest.TestCase):
    def test_empty_path_uses_tool_specific_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            policy = PathPolicy(root / "workspace", [root / "workspace"])
            image = ImageGenerateTool(policy, object())
            self.assertEqual(
                image.output_path({"path": ""}, "path", "generated_image.png", ".png", ToolContext()),
                root / "workspace/media/generated_image.png",
            )
            video = VideoGenerateTool(policy, object())
            self.assertEqual(
                video.output_path({"path": None}, "path", "generated_video.mp4", ".mp4", ToolContext()),
                root / "workspace/media/generated_video.mp4",
            )

    def test_null_duration_is_an_optional_default_not_a_crash(self) -> None:
        normalized = SemanticPolicy({})._normalize_arguments(
            "video_generate", "video_generate", {"prompt": "给我生成一段面包人的视频", "duration": None},
        )
        self.assertNotIn("duration", normalized)
        self.assertEqual(normalized["prompt"], "给我生成一段面包人的视频")

    def test_video_tool_uses_defaults_for_null_optional_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calls = {}
            class Studio:
                def recommended_scene_count(self, prompt, duration, backend):
                    return 2
                def generate_drama(self, prompt, path, scenes, seconds, steps, progress, task_id, narration, width, height, fps, sync_mode, target_duration, narration_requested=None, **kwargs):
                    calls.update(scenes=scenes, seconds=seconds, steps=steps, fps=fps, target_duration=target_duration)
                    return {"path": str(path), "duration_seconds": 2.25, "scene_count": scenes, "fps": fps, "notice": "test"}
            policy = PathPolicy(root / "workspace", [root / "workspace"])
            result = VideoGenerateTool(policy, Studio(), output_fps=0).run({
                "prompt": "面包人", "backend": "native_ltx", "duration": None, "scenes": None, "seconds_per_scene": None,
                "steps": None, "fps": None, "output_fps": None, "path": None,
            }, ToolContext())
            self.assertTrue(result.success, result.error)
            self.assertEqual(calls, {"scenes": 2, "seconds": 1.125, "steps": 24, "fps": 8, "target_duration": None})
            self.assertEqual(result.data["path"], str(root / "workspace/media/generated_video.mp4"))

    def test_interpolation_uses_result_style_not_restored_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            path = root / "workspace" / "movie.mp4"
            frames = [np.full((64, 64, 3), index * 40, dtype=np.uint8) for index in range(3)]
            MediaEncoder.write_mp4_frames(frames, path, 8, 3)
            class Studio:
                pixel_art = PixelArtProcessor()
                def recommended_scene_count(self, prompt, duration, backend):
                    return 1
                def generate_drama(self, *args, **kwargs):
                    return {"path": str(path), "style_name": "natural", "fps": 8, "scene_count": 1, "notice": "test", "duration_seconds": 0.375}
            policy = PathPolicy(root / "workspace", [root / "workspace"])
            tool = VideoGenerateTool(policy, Studio(), output_fps=12)
            result = tool.run({
                "prompt": "natural scene", "backend": "native_ltx", "duration": 1.0, "path": str(path),
            }, ToolContext(confirm=lambda message: True))
            self.assertTrue(result.success, result.error)
            self.assertEqual(result.data["interpolation"], "motion_compensation_not_neural_rife")

    def test_duration_accepts_common_chinese_and_english_forms(self) -> None:
        expected = {
            "10s": 10.0, "十秒左右": 10.0, "ten seconds": 10.0,
            "1分30秒": 90.0, "两分钟": 120.0, "十五秒": 15.0,
            "a minute": 60.0, "half a minute": 30.0,
        }
        for text, seconds in expected.items():
            with self.subTest(text=text):
                self.assertEqual(parse_duration(text), seconds)

    def test_style_is_selected_per_request(self) -> None:
        self.assertEqual(infer_style("像素风大色块"), "pixel_art")
        self.assertEqual(infer_style("写实风人物"), "natural")
        self.assertEqual(infer_style("不要像素风"), "natural")
        self.assertEqual(infer_style("水彩风景"), "watercolor")
        self.assertEqual(infer_style("水墨山水"), "ink wash")
        self.assertEqual(infer_style("二次元少女"), "anime")
        normalized = SemanticPolicy({})._normalize_arguments(
            "image_generate", "image_generate", {"prompt": "水彩面包人"},
        )
        self.assertEqual(normalized["style"], "watercolor")

    def test_style_context_is_scoped_and_restored(self) -> None:
        backend = NativeVideoBackend("unused", encoder=FakeEncoder())
        studio = MediaStudio(
            SpecialistModelHub(lambda: False, lambda: None), lambda: None,
            "image", "tts", native_backend=backend,
        )
        self.assertTrue(studio.pixel_art.enabled)
        with studio._style_context("natural"):
            self.assertFalse(studio.pixel_art.enabled)
            self.assertFalse(backend.pixel_art.enabled)
            self.assertEqual(studio._style_prompt("a person"), "a person")
        with studio._style_context("watercolor"):
            self.assertFalse(studio.pixel_art.enabled)
            self.assertIn("watercolor", studio._style_prompt("a person"))
        self.assertTrue(studio.pixel_art.enabled)
        self.assertTrue(backend.pixel_art.enabled)

    def test_draw_requests_and_style_options(self) -> None:
        self.assertEqual(SemanticPolicy.explicit_media_tool("画一只面包人"), "image_generate")
        self.assertEqual(SemanticPolicy.explicit_media_tool("draw a bread person"), "image_generate")
        self.assertIsNone(SemanticPolicy.explicit_media_tool("怎么画面包人"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tool = ImageGenerateTool(PathPolicy(root / "workspace", [root / "workspace"]), object())
            self.assertEqual(tool.style_options({
                "style": "natural", "pixel_palette": 32, "pixel_block_size": 2,
            }), {"style": "natural", "pixel_palette": 32, "pixel_block_size": 2})


if __name__ == "__main__":
    unittest.main()
