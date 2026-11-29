from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from agent.types import TaskStatus
from decision.decision import Decision
from decision.semantic_policy import SemanticPolicy
from execution.executor import TaskExecutor
from models.base import ModelRequest
from models.generative import BaseGenerativeModel, GenerationResponse
from models.rule_based import RuleBasedModel
from multimodal.coordinator import MediaCoordinator
from multimodal.continuity import TemporalContinuityController
from multimodal.encoder import MediaEncoder
from multimodal.errors import MediaGenerationError
from multimodal.prompt import StructuredMediaParser
from multimodal.soundtrack import SoundtrackComposer
from multimodal.studio import MediaStudio
from multimodal.hub import SpecialistModelHub
from planning.planner import PlanStep, TaskPlan
from tools.base import ToolContext
from tools.media_tools import ImageGenerateTool, VideoGenerateTool
from tools.registry import ToolRegistry
from tools.security import PathPolicy

from tests.helpers import make_config


class InvalidJsonModel(BaseGenerativeModel):
    def __init__(self) -> None:
        super().__init__()
        self.requests = []

    def predict(self, request):
        raise NotImplementedError

    def generate(self, request):
        self.requests.append(request)
        return GenerationResponse('{"scenes":[{"image_prompt":"two chickens",}]}', "invalid_json_model")


class MediaParsingTests(unittest.TestCase):
    def test_invalid_json_has_real_error_and_no_expensive_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "workspace").mkdir()
            policy = PathPolicy(root / "workspace", [root / "workspace"])
            model = InvalidJsonModel()
            studio = MediaStudio(
                SpecialistModelHub(lambda: False, lambda: None), lambda: model,
                root / "image", root / "tts", data_directory=root / "data" / "media",
                temp_directory=root / "data" / "tmp",
            )
            registry = ToolRegistry()
            registry.register(VideoGenerateTool(policy, studio))
            result = TaskExecutor(registry, max_retries=5, timeout_seconds=0).execute(
                TaskPlan([PlanStep("video", Decision(kind="tool", tool_name="video_generate", arguments={"prompt": "two chickens"}))]),
                ToolContext(), "bad_json", "bad_json",
            )
            self.assertEqual(result.status, TaskStatus.FAILED)
            self.assertEqual(len(result.steps[0].attempts), 1)
            self.assertEqual(result.steps[0].attempts[0].code, "MEDIA_JSON_INVALID")
            self.assertIn("storyboard_repair", result.steps[0].attempts[0].error)
            self.assertEqual(len(model.requests), 3)
            self.assertEqual(
                [request.metadata.get("purpose") for request in model.requests],
                ["video_visual_bible", "video_storyboard", "storyboard_json_repair"],
            )
            self.assertTrue(list((root / "data" / "media").rglob("storyboard.json")))

    def test_aliases_and_original_description_duration_are_preserved(self) -> None:
        text = json.dumps({"scenes": [
            {"imagePrompt": "two chickens in 3D style", "voiceover": "Chickens play basketball"},
            {"visual_prompt": "a barn gym", "narration": "They enjoy the game"},
        ]})
        scenes, warnings = StructuredMediaParser.parse_scenes(text, 2, "two chickens", "a barn")
        self.assertEqual(len(scenes), 2)
        self.assertEqual(scenes[0]["narration"], "Chickens play basketball")
        self.assertEqual(scenes[1]["image_prompt"], "a barn gym")
        description = "两只鸡打篮球的30秒短视频，3D皮克斯风格，背景音乐轻快爵士，包含鸡叫声和篮球撞击声"
        arguments = SemanticPolicy({})._normalize_arguments(
            "video_generate", "video_generate",
            {"prompt": "生成一个视频", "description": description}, source_text="给我生成这个视频",
        )
        self.assertEqual(arguments["prompt"], description)
        self.assertEqual(arguments["seconds_per_scene"], 15.0)
        self.assertEqual(RuleBasedModel().predict(ModelRequest(text="给我生成一个视频")).intent, "tool:video_generate")

    def test_empty_or_missing_scene_data_is_explicit_fallback(self) -> None:
        scenes, warnings = StructuredMediaParser.parse_scenes('{"scenes":[]}', 2, "小鸡打球", "a barn")
        self.assertEqual(len(scenes), 2)
        self.assertTrue(warnings)
        self.assertTrue(all(scene["planner_fallback"] for scene in scenes))
        self.assertEqual(scenes[0]["narration"], "")
        self.assertTrue(any("静音" in warning for warning in warnings))


class MediaArtifactTests(unittest.TestCase):
    def test_real_soundtrack_and_mp3_mix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "data" / "tmp")
            prompt = "两只鸡打篮球的30秒短视频，背景音乐轻快爵士，包含鸡叫声和篮球撞击声"
            soundtrack = SoundtrackComposer.compose(prompt, 2.0)
            self.assertIsNotNone(soundtrack)
            self.assertEqual(soundtrack["sample_rate"], 44100)
            self.assertTrue(any(event["type"] == "synthetic_basketball_bounce" for event in soundtrack["events"]))
            self.assertTrue(any("chirp" in event["type"] for event in soundtrack["events"]))
            rate = 44100
            time = np.arange(rate, dtype=np.float32) / rate
            voice = 0.1 * np.sin(2 * np.pi * 220 * time).astype(np.float32)
            voice_path = root / "voice.mp3"
            output_path = root / "mixed.mp3"
            MediaEncoder.write_mp3(voice, rate, voice_path)
            result = MediaEncoder.mix_audio(voice_path, output_path, soundtrack, 2.0)
            self.assertIn("mp3", result["format"])
            self.assertGreaterEqual(result["duration_seconds"], 1.8)
            samples, _ = MediaEncoder.read_audio(output_path)
            self.assertGreater(samples.size, 0)
            self.assertGreater(float(np.sqrt(np.mean(samples**2))), 0.001)
            metadata = MediaStudio._soundtrack_metadata(soundtrack)
            self.assertNotIn("samples", metadata)
            json.dumps(metadata, ensure_ascii=False)
            self.assertIn("chicken birds", MediaStudio._subject_constraints(prompt))
            self.assertEqual(MediaCoordinator("checkpoints/evomind_media", enabled=False).prosody_plan("test")["backend"], "default_tts")

    def test_output_path_and_external_storage_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            workspace = root / "workspace"
            policy = PathPolicy(workspace, [workspace])
            tool = VideoGenerateTool(policy, object())
            path = tool.output_path({}, "path", "movie.mp4", ".mp4", ToolContext())
            self.assertEqual(path, workspace / "media" / "movie.mp4")
            config = make_config(root, media_output_directory="../outside")
            self.assertEqual(config.values["media_output_directory"], "workspace/media")
            self.assertTrue(config.warnings)
            self.assertEqual(policy.resolve("workspace/media/demo.png"), workspace / "media" / "demo.png")

    def test_image_dimensions_and_output_path_are_forwarded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            policy = PathPolicy(root / "workspace", [root / "workspace"])
            calls = {}
            class Studio:
                def generate_image(self, prompt, path, steps, progress, width, height, seed):
                    calls.update(width=width, height=height)
                    return {"width": width, "height": height}
            result = ImageGenerateTool(policy, Studio()).run({
                "prompt": "a blue bird", "width": 1024, "height": 576,
            }, ToolContext())
            self.assertTrue(result.success, result.error)
            self.assertEqual(calls, {"width": 1024, "height": 576})
            normalized = SemanticPolicy({})._normalize_arguments(
                "image_generate", "image_generate",
                {"prompt": "生成一张宽1024像素、高576像素的图片，保存为 workspace/media/repro_custom.png"},
            )
            self.assertEqual((normalized["width"], normalized["height"]), (1024, 576))
            self.assertEqual(normalized["path"], "workspace/media/repro_custom.png")
            audio = SemanticPolicy({})._normalize_arguments(
                "audio_generate", "audio_generate",
                {"text": "生成纯音频，内容：你好，保存为 workspace/media/repro_pure_audio.mp3"},
            )
            self.assertEqual(audio["text"], "你好")
            self.assertEqual(audio["path"], "workspace/media/repro_pure_audio.mp3")

    def test_native_tool_forwards_duration_and_explicit_narration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            policy = PathPolicy(root / "workspace", [root / "workspace"])
            calls = {}
            class Studio:
                def recommended_scene_count(self, prompt, duration, backend):
                    return 2
                def generate_drama(self, prompt, path, scenes, seconds, steps, progress, task_id, narration, width, height, fps, sync_mode, target_duration, narration_requested=None):
                    calls.update(seconds=seconds, narration=narration, scenes=scenes)
                    return {"path": str(path), "duration_seconds": 2.25, "scene_count": scenes, "notice": "test", "fps": fps}
            result = VideoGenerateTool(policy, Studio(), output_fps=0).run({
                "prompt": "两只小鸡打篮球", "backend": "native_ltx", "duration": 2, "narration": "加油",
            }, ToolContext())
            self.assertTrue(result.success, result.error)
            self.assertEqual(calls, {"seconds": 1.0, "narration": "加油", "scenes": 2})
            normalized = SemanticPolicy({})._normalize_arguments(
                "video_generate", "video_generate", {"prompt": "两只小鸡打篮球", "duration": 2},
            )
            self.assertEqual(normalized["seconds_per_scene"], 1.0)
            studio = MediaStudio(
                SpecialistModelHub(lambda: False, lambda: None),
                lambda: self.fail("明确中文旁白不应再次生成"),
                root / "image", root / "tts",
            )
            self.assertEqual(studio._resolve_narration([], "zh", "加油"), "加油")

    def test_lazy_main_model_does_not_reload_eagerly(self) -> None:
        from unittest.mock import patch
        from agent.core import LocalAgent
        with tempfile.TemporaryDirectory() as temporary:
            agent = LocalAgent(make_config(Path(temporary)))
            try:
                agent.config.values["lazy_main_model"] = True
                with patch.object(agent.model, "load") as load:
                    agent._reload_main_model()
                    load.assert_not_called()
                agent.config.values["lazy_main_model"] = False
                with patch.object(agent.model, "load") as load:
                    agent._reload_main_model()
                    load.assert_called_once_with()
            finally:
                agent.close()

    def test_loaded_server_does_not_start_a_duplicate_process(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from models.base import ModelState
        from models.local_server import LlamaServerSettings, LocalLlamaServerModel
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = LocalLlamaServerModel(LlamaServerSettings(root / "server.exe", root / "model.gguf"))
            model._state = ModelState.LOADED
            model._process = SimpleNamespace(poll=lambda: None)
            model._port = 12345
            with patch.object(model, "_free_port", side_effect=AssertionError("不应重复启动服务")):
                model.load()
            self.assertEqual(model._port, 12345)


class RealMediaModelTests(unittest.TestCase):
    def test_three_self_models_are_loaded_and_predict(self) -> None:
        directory = Path("checkpoints/evomind_media")
        required = [directory / "shot_planner.pt", directory / "prosody_planner.pt", directory / "transition_planner.pt"]
        if not all(path.is_file() for path in required):
            self.skipTest("需要先训练三个专业模型")
        coordinator = MediaCoordinator(directory, enabled=True)
        try:
            self.assertEqual(coordinator.shot_plan("谷仓体育馆全景，鸡在球场中活动")["label"], "shot_wide")
            self.assertEqual(coordinator.prosody_plan("用轻快活泼的语气讲述比赛")["label"], "voice_bright")
            image = Image.new("RGB", (96, 72), "blue")
            score = TemporalContinuityController.compare(image, image)
            self.assertEqual(coordinator.transition_plan(score)["label"], "transition_blend")
            status = coordinator.status()
            self.assertTrue(status["shot_planner_loaded"])
            self.assertTrue(status["prosody_planner_loaded"])
            self.assertTrue(status["transition_planner_loaded"])
        finally:
            coordinator.close()

    def test_disabled_or_uncertain_models_use_safe_fallback(self) -> None:
        coordinator = MediaCoordinator("checkpoints/does-not-exist", enabled=False)
        self.assertEqual(coordinator.shot_plan("任何输入")["backend"], "llm_storyboard")
        self.assertEqual(coordinator.prosody_plan("任何输入")["speed"], 1.0)
        self.assertEqual(coordinator.transition_plan(object())["backend"], "deterministic")


if __name__ == "__main__":
    unittest.main()
