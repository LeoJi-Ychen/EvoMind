from __future__ import annotations

import json
import unittest
from pathlib import Path

from PIL import Image

from multimodal.continuity import TemporalContinuityController
from multimodal.encoder import MediaEncoder
from multimodal.language import matches_language, target_language
from multimodal.studio import MediaStudio
from multimodal.hub import SpecialistModelHub
from models.generative import GenerationResponse

from tests.helpers import AgentTestCase
from tests.test_v03_local_model import FakeLocalLanguageModel


class BilingualFakeModel(FakeLocalLanguageModel):
    def generate(self, request):
        language = request.metadata.get("language", "zh")
        purpose = request.metadata.get("purpose")
        if purpose == "video_visual_bible":
            text = "blue futuristic city, glowing violet ring, consistent cinematic lighting"
        elif purpose == "video_storyboard":
            narration = "一颗奇点点亮城市" if language == "zh" else "A singularity lights the city"
            text = json.dumps({"scenes": [{
                "image_prompt": "a glowing singularity above a futuristic city",
                "narration": narration,
            }]})
        elif purpose == "narration_language_localization":
            text = "一颗奇点照亮城市" if language == "zh" else "A singularity illuminates the city"
        else:
            text = "unused"
        return GenerationResponse(text, self.architecture)


class LanguageAndContinuityTests(AgentTestCase):
    def test_target_language_and_language_matching(self) -> None:
        self.assertEqual(target_language("用中文生成一段视频"), "zh")
        self.assertEqual(target_language("Generate an English video"), "en")
        self.assertEqual(target_language("生成视频，in English"), "en")
        self.assertEqual(target_language("Generate video，用中文"), "zh")
        self.assertTrue(matches_language("中文旁白", "zh"))
        self.assertTrue(matches_language("English narration", "en"))
        self.assertFalse(matches_language("中文 narration", "en"))

    def test_continuity_metrics_and_transition_frames(self) -> None:
        red = Image.new("RGB", (640, 480), "red")
        same = red.copy()
        blue = Image.new("RGB", (640, 480), "blue")
        controller = TemporalContinuityController()
        self.assertAlmostEqual(controller.compare(red, same).luminance_ssim, 1.0)
        self.assertLess(controller.compare(red, blue).luminance_ssim, 1.0)
        frames = controller.transition_frames(red, blue, 6)
        self.assertEqual(len(frames), 6)
        self.assertEqual(frames[0].size, (640, 480))
        self.assertEqual(controller.reference_frame([red, blue]).size, (640, 480))

    def test_mp4_transition_frames_are_encoded(self) -> None:
        output = self.root / "workspace" / "transition.mp4"
        result = MediaEncoder.write_mp4(
            [Image.new("RGB", (640, 480), "red"), Image.new("RGB", (640, 480), "blue")],
            output, seconds_per_image=0.5, fps=10, transition_frames=4,
        )
        self.assertEqual(result["transition_frames"], 4)
        self.assertGreaterEqual(result["duration_seconds"], 0.9)
        self.assertTrue(any(stream["codec"] == "h264" for stream in result["streams"]))

    def test_storyboard_respects_chinese_and_english(self) -> None:
        model = BilingualFakeModel()
        model.initialize()
        model.load()
        hub = SpecialistModelHub(lambda: False, lambda: None)
        studio = MediaStudio(hub, lambda: model, self.root / "image", self.root / "tts")
        for language, prompt in (("zh", "生成奇点视频"), ("en", "Generate singularity video")):
            with self.subTest(language=language):
                scenes = studio._storyboard_batches(prompt, 1, "consistent blue city", language)
                self.assertEqual(len(scenes), 1)
                self.assertTrue(matches_language(scenes[0]["narration"], language))

    def test_narration_is_localized_when_model_uses_wrong_language(self) -> None:
        model = BilingualFakeModel()
        model.initialize()
        model.load()
        studio = MediaStudio(SpecialistModelHub(lambda: False, lambda: None), lambda: model, self.root / "image", self.root / "tts")
        self.assertTrue(matches_language(studio._localize_narration("English sentence", "zh"), "zh"))
        self.assertTrue(matches_language(studio._localize_narration("中文句子", "en"), "en"))


if __name__ == "__main__":
    unittest.main()
