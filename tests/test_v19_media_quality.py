from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from decision.semantic_policy import SemanticPolicy
from multimodal.audio import MeloTTSSynthesizer
from multimodal.encoder import MediaEncoder
from multimodal.errors import MediaGenerationError
from multimodal.parameters import parse_duration
from multimodal.soundtrack import SoundtrackComposer
from multimodal.studio import MediaStudio
from multimodal.hub import SpecialistModelHub
from tools.base import ToolContext
from tools.media_tools import VideoGenerateTool
from tools.security import PathPolicy


class DurationAndPromptTests(unittest.TestCase):
    def test_duration_units_and_original_screenshot_request(self) -> None:
        self.assertEqual(parse_duration("10s"), 10.0)
        self.assertEqual(parse_duration("10秒左右"), 10.0)
        self.assertEqual(parse_duration("约1分钟"), 60.0)
        for invalid in (True, None, float("nan"), float("inf")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_duration(invalid)
        normalized = SemanticPolicy({})._normalize_arguments(
            "video_generate", "video_generate",
            {"prompt": "给我生成性格美女舞蹈的视频时长10秒左右", "duration": "10s"},
        )
        self.assertEqual(normalized["duration"], 10.0)
        self.assertEqual(normalized["seconds_per_scene"], 5.0)

    def test_video_tool_preserves_total_duration_and_dance_scene_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            calls = {}
            class Studio:
                def recommended_scene_count(self, prompt, duration, backend):
                    return MediaStudio.recommended_scene_count(prompt, duration, backend)
                def generate_drama(self, prompt, path, scenes, seconds, steps, progress, task_id, narration, width, height, fps, sync_mode, target_duration, narration_requested=None):
                    calls.update(scenes=scenes, seconds=seconds, target_duration=target_duration)
                    return {"path": str(path), "duration_seconds": target_duration, "scene_count": scenes, "fps": fps, "notice": "test"}
            policy = PathPolicy(root / "workspace", [root / "workspace"])
            result = VideoGenerateTool(policy, Studio(), output_fps=0).run({
                "prompt": "给我生成性格美女舞蹈的视频时长10秒左右", "duration": "10s", "backend": "native_ltx",
            }, ToolContext())
            self.assertTrue(result.success, result.error)
            self.assertEqual(calls, {"scenes": 5, "seconds": 2.0, "target_duration": 10.0})
            counts = MediaStudio._scene_frame_counts(2.0, 5, 8, 10.0)
            self.assertTrue(all((count - 1) % 8 == 0 for count in counts))
            self.assertLessEqual(abs(sum(counts) / 8 - 10), 0.5)
            self.assertEqual(MediaStudio._scene_frame_counts(5.0, 4, 8, 10.0), [17, 17, 25, 25])

    def test_cpu_fallback_is_explicit_and_bounded(self) -> None:
        from unittest.mock import patch
        from models.local_server import LlamaServerSettings, LocalLlamaServerModel
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = LocalLlamaServerModel(LlamaServerSettings(root / "server.exe", root / "model.gguf"))
            with patch.object(
                model, "_load_backend",
                side_effect=[RuntimeError("cudaMalloc failed: out of memory"), None],
            ) as load:
                model.load()
            self.assertEqual(load.call_count, 2)
            self.assertEqual(model.settings.gpu_layers, 16)
            self.assertFalse(model.status()["cpu_fallback_after_oom"])
            self.assertEqual(model.status()["gpu_fallback_layers_after_oom"], 16)
            with patch.object(
                model, "_load_backend",
                side_effect=[RuntimeError("out of memory"), RuntimeError("bad allocation"), RuntimeError("CUDA error"), None],
            ) as fallback:
                model.load()
            self.assertEqual(fallback.call_count, 4)
            self.assertEqual(model.settings.gpu_layers, 0)
            self.assertTrue(model.status()["cpu_fallback_after_oom"])
            self.assertIn("CPU", model.status()["device_info"])

    def test_vision_loader_uses_local_low_memory_offload(self) -> None:
        import json
        import torch
        from unittest.mock import patch
        from multimodal.vision import QwenVisionAnalyzer
        class Model(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
        class File:
            def __init__(self, path):
                self.path = path
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return None
            def keys(self):
                return ["weight"]
            def get_tensor(self, key):
                return torch.ones(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"weight": "model.safetensors"},
            }), encoding="utf-8")
            with patch("transformers.AutoConfig.from_pretrained", return_value=object()), patch(
                "transformers.Qwen2VLForConditionalGeneration", Model,
            ), patch("multimodal.vision.SafeTensorFile", File), patch(
                "accelerate.utils.set_module_tensor_to_device",
            ) as setter:
                setter.side_effect = lambda module, name, device, **kwargs: module._parameters.__setitem__(
                    name, torch.nn.Parameter(kwargs["value"].to(device=device, dtype=kwargs["dtype"]), requires_grad=False),
                )
                QwenVisionAnalyzer(root)._stream_load(torch.float16, "cpu")
            self.assertEqual(setter.call_args.args[2], "cpu")
            self.assertEqual(setter.call_args.kwargs["value"].item(), 1.0)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"weight": "../escape.safetensors"},
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                QwenVisionAnalyzer(root)._stream_load(torch.float16, "cpu")

    def test_backend_failure_restarts_with_reduced_layers(self) -> None:
        import urllib.error
        from unittest.mock import patch
        from models.base import ModelState
        from models.generative import GenerationRequest
        from models.local_server import LlamaServerSettings, LocalLlamaServerModel
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = LocalLlamaServerModel(LlamaServerSettings(root / "server.exe", root / "model.gguf", gpu_layers=16))
            model._state = ModelState.LOADED
            model._port = 12345
            model._process = SimpleNamespace(poll=lambda: 1, returncode=1)
            def reload():
                model._state = ModelState.LOADED
                model._port = 12345
            with patch.object(model, "_log_tail", return_value="CUDA error: bad allocation"), patch.object(
                model, "load", side_effect=reload,
            ), patch.object(model._opener, "open", side_effect=urllib.error.URLError("refused")):
                with self.assertRaises(RuntimeError) as error:
                    model.generate(GenerationRequest(prompt="test"))
            self.assertIn("本地推理连接中断", str(error.exception))
            self.assertEqual(model.settings.gpu_layers, 8)
            self.assertEqual(model.status()["gpu_fallback_layers_after_oom"], 8)

    def test_clip_tokens_respects_actual_clip_limit(self) -> None:
        from multimodal.imagegen import clip_tokens
        from transformers import CLIPTokenizer
        tokenizer = CLIPTokenizer.from_pretrained("checkpoints/stable-diffusion-v1-5/tokenizer", local_files_only=True)
        text = "one adult woman, full-body dance pose, visible feet, natural anatomy, " + "elegant stage lighting and detailed costume, " * 12
        result = clip_tokens(text, tokenizer)
        self.assertLessEqual(len(tokenizer(result, add_special_tokens=True)["input_ids"]), 77)
        self.assertIn("full-body", result)
        self.assertIn("one adult woman", result)

    def test_t5_motion_prompt_compaction_is_explicit(self) -> None:
        from multimodal.streaming_text import StreamingT5Encoder
        with tempfile.TemporaryDirectory() as temporary:
            encoder = StreamingT5Encoder("checkpoints/LTX-Video", Path(temporary))
            encoder.initialize()
            text = "one adult woman performing an elegant full-body dance on a stable stage, " * 20
            compact, report = encoder.compact_text(text)
            self.assertTrue(report["compacted"])
            self.assertLessEqual(encoder._source_token_count(compact), 128)
            self.assertIn("one adult woman", compact)
            self.assertIn("prefix_suffix", report["method"])

    def test_human_prompt_does_not_exclude_people(self) -> None:
        studio = MediaStudio(SpecialistModelHub(lambda: False, lambda: None), lambda: None, "image", "tts")
        negative = studio._negative_prompt("一位美女在舞台上跳舞")
        self.assertIn("duplicate person", negative)
        self.assertNotIn(", people, person, human, portrait, face", negative)
        constraints = studio._subject_constraints("一位美女在舞台上跳舞")
        self.assertIn("one adult woman", constraints)
        self.assertIn("full-body", constraints)
        prompt = studio._scene_prompt({"image_prompt": "one adult woman dancing on stage"}, "red dress, fixed stage")
        self.assertIn("full-body", prompt)
        self.assertIn("red dress", prompt)
        self.assertTrue(studio.is_human_prompt("Charismatic beauty"))
        english = studio._scene_prompt({
            "image_prompt": "Charismatic beauty in streetwear", "motion_prompt": "She dances on a rooftop",
        }, "fixed rooftop")
        self.assertIn("one adult woman", english)
        self.assertIn("full-body", english)
        studio.hub.active_name = "native_video"
        deferred = studio._check_subject(Path("not-needed.png"), "Charismatic beauty dancing")
        self.assertEqual(deferred["status"], "deferred")

    def test_save_path_aliases_and_original_text_fallback(self) -> None:
        for tool, arguments in (
            ("audio_generate", {"content": "你好", "save_path": "workspace/media/custom.mp3"}),
            ("image_generate", {"prompt": "a dancer", "save_path": "workspace/media/custom.png"}),
            ("video_generate", {"prompt": "a dancer", "save_path": "workspace/media/custom.mp4"}),
        ):
            with self.subTest(tool=tool):
                expected_path = arguments["save_path"]
                normalized = SemanticPolicy({})._normalize_arguments(tool, tool, arguments)
                self.assertEqual(normalized["path"], expected_path)
                self.assertNotIn("save_path", normalized)
        normalized = SemanticPolicy({})._normalize_arguments(
            "audio_generate", "audio_generate", {"content": "你好"},
            source_text="生成纯音频，内容为：你好。保存为 workspace/media/original.mp3",
        )
        self.assertEqual(normalized["path"], "workspace/media/original.mp3")

    def test_speech_text_is_not_the_generation_command(self) -> None:
        normalized = SemanticPolicy({})._normalize_arguments(
            "audio_generate", "audio_generate", {"text": "生成纯音频，你好。保存为 workspace/media/voice.mp3"},
        )
        self.assertEqual(normalized["text"], "你好")
        self.assertEqual(normalized["path"], "workspace/media/voice.mp3")
        self.assertEqual(SemanticPolicy._spoken_text("将今天天气很好转换成语音"), "今天天气很好")


class SubjectValidationTests(unittest.TestCase):
    def test_conflicting_count_is_review_but_definite_absence_is_failure(self) -> None:
        from multimodal.hub import SpecialistModelHub
        hub = SpecialistModelHub(lambda: False, lambda: None)
        hub.run = lambda name, loader, operation: "one person, no person, full body, both feet visible"
        studio = MediaStudio(hub, lambda: None, "image", "tts", vision_model_path="vision")
        result = studio._check_subject(Path("frame.png"), "Charismatic beauty dancing")
        self.assertEqual(result["status"], "review")
        self.assertTrue(result["count_conflict"])
        self.assertIn("one person, no person", result["analysis"])
        hub.run = lambda name, loader, operation: "no person"
        self.assertEqual(studio._check_subject(Path("frame.png"), "a woman dancing")["status"], "failed")

    def test_subject_mismatch_does_not_restart_whole_task(self) -> None:
        from agent.types import StepRecord, TaskResult, TaskStatus, ToolResult
        from learning.reflection import FailureDiagnoser, IterationEngine
        result = TaskResult("task", "video", TaskStatus.FAILED, "", error="主体未通过")
        result.steps = [StepRecord(
            "step_1", "video_generate", {}, status=TaskStatus.FAILED,
            attempts=[ToolResult.fail("主体未通过", "MEDIA_SUBJECT_MISMATCH")],
        )]
        self.assertEqual(FailureDiagnoser().diagnose(result).category, "media_capability")
        iteration = IterationEngine(max_attempts=1).improve(object(), result)
        self.assertIsNone(iteration.after_status)
        self.assertFalse(iteration.improved)


class LocalResourceIsolationTests(unittest.TestCase):
    def test_media_context_and_gpu_budget_restore_after_unload(self) -> None:
        from unittest.mock import patch
        from agent.core import LocalAgent
        from models.base import ModelState
        from models.local_server import LlamaServerSettings, LocalLlamaServerModel
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = LocalLlamaServerModel(LlamaServerSettings(
                root / "server.exe", root / "model.gguf", context_size=16384, gpu_layers=-1,
            ))
            agent = object.__new__(LocalAgent)
            agent.model = model
            agent.config = SimpleNamespace(values={"media_model_context_size": 4096, "media_model_gpu_layers": 16})
            agent._media_model_settings_backup = None
            agent._generation_sink = None
            def loaded(checkpoint=None):
                model._state = ModelState.LOADED
            with patch.object(model, "_load_backend", side_effect=loaded):
                self.assertIs(agent._loaded_media_model(), model)
            self.assertEqual(model.settings.context_size, 4096)
            self.assertEqual(model.settings.gpu_layers, 16)
            self.assertTrue(agent._unload_main_model())
            self.assertEqual(model.settings.context_size, 16384)
            self.assertEqual(model.settings.gpu_layers, -1)
            self.assertIsNone(agent._media_model_settings_backup)

    def test_server_log_is_per_process_and_excludes_previous_start(self) -> None:
        import os
        from models.local_server import LlamaServerSettings, LocalLlamaServerModel
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = LocalLlamaServerModel(LlamaServerSettings(root / "server.exe", root / "model.gguf"))
            self.assertEqual(model._server_log_path().name, f"llama_server_{os.getpid()}.log")
            path = root / "service.log"
            path.write_text("historical cudaMalloc failed", encoding="utf-8")
            model._log_offset = path.stat().st_size
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\ncurrent connection error")
            detail = model._log_tail(path)
            self.assertIn("current connection error", detail)
            self.assertNotIn("historical", detail)


class StoryboardProtocolTests(unittest.TestCase):
    def test_one_json_repair_and_no_unrequested_narration(self) -> None:
        import json
        from models.generative import GenerationResponse
        class Model:
            def __init__(self):
                self.calls = []
            def generate(self, request):
                self.calls.append(request)
                if request.metadata.get("purpose") == "storyboard_json_repair":
                    text = json.dumps({"scenes": [
                        {"image_prompt": "one adult woman dancing", "motion_prompt": "turn left", "narration": ""},
                        {"image_prompt": "same woman dancing", "motion_prompt": "finish pose", "narration": ""},
                    ]})
                else:
                    text = '{"scenes":[{"image_prompt":"one adult woman dancing",}]}'
                return GenerationResponse(text, "test")
        with tempfile.TemporaryDirectory() as temporary:
            model = Model()
            studio = MediaStudio(
                SpecialistModelHub(lambda: False, lambda: None), lambda: model,
                Path(temporary) / "image", Path(temporary) / "tts",
                data_directory=Path(temporary) / "data/media",
            )
            scenes = studio._storyboard("one woman dancing", 2, 1, 2, "one woman", "en", native_motion=True, narration_requested=False)
            self.assertEqual(len(scenes), 2)
            self.assertTrue(all(scene["narration"] == "" for scene in scenes))
            self.assertEqual(len(model.calls), 2)
            self.assertEqual(model.calls[1].metadata["purpose"], "storyboard_json_repair")
            self.assertTrue(all(call.metadata["response_format"] == {"type": "json_object"} for call in model.calls))
            self.assertEqual(studio._scene_narrations(scenes, "en", None, include_generated=False), ["", ""])

    def test_invalid_repair_stops_after_one_attempt(self) -> None:
        from models.generative import GenerationResponse
        class Model:
            def __init__(self):
                self.calls = []
            def generate(self, request):
                self.calls.append(request)
                return GenerationResponse('{"scenes":[{"image_prompt":"broken",}]}', "test")
        with tempfile.TemporaryDirectory() as temporary:
            model = Model()
            studio = MediaStudio(
                SpecialistModelHub(lambda: False, lambda: None), lambda: model,
                Path(temporary) / "image", Path(temporary) / "tts",
                data_directory=Path(temporary) / "data/media",
            )
            with self.assertRaises(MediaGenerationError) as error:
                studio._storyboard("broken", 1, 1, 1, "world", "en")
            self.assertEqual(error.exception.code, "MEDIA_JSON_INVALID")
            self.assertEqual(error.exception.stage, "storyboard_repair")
            self.assertEqual(len(model.calls), 2)
            self.assertIn("storyboard_repair.json", {path.name for path in (Path(temporary) / "data/media").rglob("*.json")})


class CheckpointConversionTests(unittest.TestCase):
    def test_fp16_conversion_preserves_tensors_and_original(self) -> None:
        import torch
        from safetensors.torch import save_file
        from models.deployment import file_sha256
        from models.quantization import convert_safetensors_fp16
        from multimodal.safetensors_io import SafeTensorFile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.safetensors"
            destination = root / "converted.safetensors"
            save_file({
                "weight": torch.tensor([1.0, 2.0], dtype=torch.float8_e4m3fn),
                "stats": torch.tensor([1.5], dtype=torch.bfloat16),
            }, str(source))
            digest = file_sha256(source)
            result = convert_safetensors_fp16(source, destination, expected_sha256=digest)
            self.assertEqual(result["tensor_count"], 2)
            self.assertFalse(result["new_model_trained"])
            with SafeTensorFile(destination) as handle:
                actual = handle.get_tensor("weight")
                self.assertEqual(actual.dtype, torch.float16)
                self.assertTrue(torch.equal(actual, torch.tensor([1.0, 2.0], dtype=torch.float16)))
                self.assertEqual(handle.get_tensor("stats").view(torch.int16).item(), torch.tensor(1.5, dtype=torch.bfloat16).view(torch.int16).item())
            with SafeTensorFile(source) as handle:
                self.assertEqual(handle.get_tensor("weight").dtype, torch.float8_e4m3fn)
            self.assertEqual(file_sha256(source), digest)
            self.assertFalse(destination.with_name(destination.name + ".part").exists())
            with self.assertRaises(FileExistsError):
                convert_safetensors_fp16(source, destination)


class AudioAndEncodingTests(unittest.TestCase):
    def test_chunking_keeps_text_and_rejects_silence(self) -> None:
        text = "这是一句需要自然停顿的中文。" * 50
        chunks = MeloTTSSynthesizer._chunks(text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 96 for chunk in chunks))
        self.assertEqual("".join(chunks), text)
        synthesizer = MeloTTSSynthesizer("unused")
        synthesizer.sample_rate = 44100
        synthesizer.tts = SimpleNamespace(generate=lambda *args, **kwargs: SimpleNamespace(samples=np.zeros(44100, dtype=np.float32)))
        with self.assertRaises(MediaGenerationError) as error:
            synthesizer.synthesize("你好")
        self.assertEqual(error.exception.code, "AUDIO_SYNTHESIS_EMPTY")

    def test_loudness_normalization_does_not_clip(self) -> None:
        rate = 44100
        samples = 0.01 * np.sin(2 * np.pi * 220 * np.arange(rate, dtype=np.float32) / rate)
        normalized, report = MediaEncoder.normalize_audio(samples)
        self.assertAlmostEqual(float(np.sqrt(np.mean(normalized**2))), 0.08, delta=0.002)
        self.assertLessEqual(float(np.max(np.abs(normalized))), 0.95)
        self.assertGreater(report["gain"], 1.0)
        with self.assertRaises(ValueError):
            MediaEncoder.normalize_audio(np.zeros(100, dtype=np.float32))

    def test_procedural_music_has_arrangement_and_valid_samples(self) -> None:
        result = SoundtrackComposer.compose("古风音乐", 2.0)
        self.assertEqual(result["events"][0]["bpm"], 86)
        self.assertIn("melody", result["events"][0]["parts"])
        self.assertGreater(float(np.sqrt(np.mean(result["samples"]**2))), 0.02)
        self.assertLessEqual(float(np.max(np.abs(result["samples"]))), 0.95)

    def test_no_narration_does_not_load_tts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            studio = MediaStudio(SpecialistModelHub(lambda: False, lambda: None), lambda: None, "image", "tts")
            records = studio._drama_audio([{"narration": ""}], "zh", None, Path(temporary), None)
            self.assertEqual(records[0]["duration_seconds"], 0.0)
            self.assertIsNone(records[0]["audio_path"])

    def test_storyboard_preserves_source_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            result = MediaEncoder.write_mp4([
                Image.new("RGB", (768, 448), "red"), Image.new("RGB", (768, 448), "blue"),
            ], root / "wide.mp4", seconds_per_image=0.2, fps=8)
            self.assertEqual((result["width"], result["height"]), (768, 448))

    def test_mci_interpolation_keeps_duration_and_audio_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            rate = 44100
            samples = 0.1 * np.sin(2 * np.pi * 220 * np.arange(rate, dtype=np.float32) / rate)
            audio = root / "voice.mp3"
            MediaEncoder.write_mp3(samples, rate, audio)
            frames = [np.full((64, 64, 3), index * 20, dtype=np.uint8) for index in range(8)]
            path = root / "source.mp4"
            MediaEncoder.write_mp4_frames(frames, path, 8, 8, audio)
            result = MediaEncoder.interpolate_mp4(path, 24)
            self.assertEqual(result["output_fps"], 24)
            self.assertEqual(result["source_fps"], 8.0)
            self.assertEqual(Path(result["path"]), path)
            self.assertTrue(Path(result["path"]).is_file())
            self.assertGreaterEqual(result["frame_count"], 20)
            self.assertLess(abs(result["duration_seconds"] - 1.0), 0.2)
            decoded, _ = MediaEncoder.read_audio(path)
            original, _ = MediaEncoder.read_audio(audio)
            count = min(len(decoded), len(original))
            correlation = float(np.corrcoef(decoded[:count], original[:count])[0, 1])
            self.assertGreater(correlation, 0.98)


if __name__ == "__main__":
    unittest.main()
