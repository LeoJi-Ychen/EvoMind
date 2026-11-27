from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from multimodal.audio import MeloTTSSynthesizer, WhisperTranscriber
from multimodal.encoder import MediaEncoder


ROOT = Path(__file__).resolve().parents[1]
RUN_REAL = os.environ.get("LOCALAI_RUN_REAL_MODEL_TESTS") == "1"
TTS = ROOT / "checkpoints" / "vits-melo-tts-zh_en"
WHISPER = ROOT / "checkpoints" / "faster-whisper-small"


@unittest.skipUnless(RUN_REAL and (TTS / "model.onnx").is_file(), "需要真实 MeloTTS 权重")
class RealSpeechTests(unittest.TestCase):
    def test_chinese_mp3_synthesis_and_whisper_transcription(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            synthesizer = MeloTTSSynthesizer(TTS).load()
            try:
                samples, rate = synthesizer.synthesize("你好，我是奇点，正在本地合成语音。")
                self.assertGreater(samples.size, rate)
                mp3 = Path(temporary) / "speech.mp3"
                media = MediaEncoder.write_mp3(samples, rate, mp3)
                self.assertEqual(media["format"], "mp3")
            finally:
                synthesizer.unload()
            transcriber = WhisperTranscriber(WHISPER).load()
            try:
                result = transcriber.transcribe(mp3, language="zh")
                self.assertGreater(len(result["text"]), 2)
                self.assertGreater(result["duration"], 0.5)
            finally:
                transcriber.unload()


@unittest.skipUnless(RUN_REAL and (ROOT / "checkpoints" / "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf").is_file(), "需要真实 7B 权重")
class RealLongTextTests(unittest.TestCase):
    def test_map_reduce_summary_with_chunk_citations(self) -> None:
        from models.local_gguf import GGUFSettings, LocalGGUFModel
        from multimodal.long_text import LongTextProcessor
        model = LocalGGUFModel(GGUFSettings(
            ROOT / "checkpoints" / "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
            context_size=4096, gpu_layers=-1, threads=8,
        ))
        model.initialize()
        model.load()
        try:
            text = (ROOT / "README.md").read_text(encoding="utf-8")[:12000]
            result = LongTextProcessor(model, chunk_chars=5000).summarize(text, "总结模型架构和主要能力")
            self.assertGreaterEqual(result["chunks"], 2)
            self.assertTrue(result["summary"])
            self.assertEqual(result["method"], "map_reduce_with_chunk_citations")
        finally:
            model.unload()


@unittest.skipUnless(RUN_REAL and (ROOT / "checkpoints" / "stable-diffusion-v1-5" / "model_index.json").is_file(), "需要真实 Stable Diffusion 权重")
class RealImageGenerationTests(unittest.TestCase):
    def test_generate_real_png(self) -> None:
        from multimodal.imagegen import StableDiffusionImageGenerator
        with tempfile.TemporaryDirectory() as temporary:
            generator = StableDiffusionImageGenerator(ROOT / "checkpoints" / "stable-diffusion-v1-5").load()
            try:
                result = generator.generate(
                    "a glowing singularity above a futuristic city, digital art",
                    Path(temporary) / "singularity.png", width=256, height=256, steps=4,
                )
                self.assertTrue(Path(result["path"]).is_file())
                self.assertGreater(Path(result["path"]).stat().st_size, 1000)
            finally:
                generator.unload()


@unittest.skipUnless(RUN_REAL and (ROOT / "checkpoints" / "Qwen2-VL-2B-Instruct" / "model-00001-of-00002.safetensors").is_file(), "需要真实 Qwen2-VL 完整分片")
class RealVisionTests(unittest.TestCase):
    def test_real_image_analysis(self) -> None:
        from multimodal.vision import QwenVisionAnalyzer
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / "red.png"
            Image.new("RGB", (256, 256), "red").save(image)
            analyzer = QwenVisionAnalyzer(ROOT / "checkpoints" / "Qwen2-VL-2B-Instruct", max_tokens=64).load()
            try:
                result = analyzer.analyze_image(image, "这张图片主要是什么颜色？只回答颜色名称。")
                self.assertTrue(result)
                self.assertIn("红", result)
            finally:
                analyzer.unload()
    def test_video_frame_analysis(self) -> None:
        from multimodal.vision import QwenVisionAnalyzer
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary) / "colors.mp4"
            MediaEncoder.write_mp4(
                [Image.new("RGB", (640, 480), "red"), Image.new("RGB", (640, 480), "blue")],
                video, seconds_per_image=1, fps=10,
            )
            analyzer = QwenVisionAnalyzer(ROOT / "checkpoints" / "Qwen2-VL-2B-Instruct", max_tokens=96).load()
            try:
                result = analyzer.analyze_video(video, "请描述这些按时间排列的视频帧中的主要颜色变化。")
                self.assertTrue(result)
            finally:
                analyzer.unload()


@unittest.skipUnless(RUN_REAL and (ROOT / "checkpoints" / "stable-diffusion-v1-5" / "model_index.json").is_file(), "需要真实图像、语音和文本模型")
class RealVideoProductionTests(unittest.TestCase):
    def test_narrated_storyboard_mp4(self) -> None:
        from models.local_gguf import GGUFSettings, LocalGGUFModel
        from multimodal.hub import SpecialistModelHub
        from multimodal.studio import MediaStudio
        model = LocalGGUFModel(GGUFSettings(
            ROOT / "checkpoints" / "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
            context_size=2048, gpu_layers=-1, threads=8,
        ))
        model.initialize()
        model.load()
        hub = SpecialistModelHub(lambda: model.unload() or True, model.load)
        studio = MediaStudio(hub, lambda: model, ROOT / "checkpoints" / "stable-diffusion-v1-5", TTS)
        try:
            with tempfile.TemporaryDirectory() as temporary:
                result = studio.generate_video(
                    "一颗发光的奇点悬浮在未来城市上空，镜头缓慢前进",
                    Path(temporary) / "singularity.mp4", scene_count=1,
                    seconds_per_scene=2, image_steps=4,
                )
                self.assertEqual(result["scene_count"], 1)
                self.assertGreaterEqual(result["duration_seconds"], 2)
                self.assertTrue(any(stream["codec"] == "h264" for stream in result["streams"]))
                self.assertTrue(any(stream["codec"] == "aac" for stream in result["streams"]))
                self.assertRegex(result["narration"], r"[\u4e00-\u9fff]")
        finally:
            model.unload()


@unittest.skipUnless(RUN_REAL and (TTS / "model.onnx").is_file(), "需要真实长音频与长视频验证")
class RealLongMediaTests(unittest.TestCase):
    def test_audio_and_video_longer_than_sixty_seconds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            text = "奇点正在验证长音频与长视频生成，所有内容都在本地完成。" * 70
            synthesizer = MeloTTSSynthesizer(TTS).load()
            try:
                samples, rate = synthesizer.synthesize(text)
            finally:
                synthesizer.unload()
            audio = Path(temporary) / "long.mp3"
            audio_info = MediaEncoder.write_mp3(samples, rate, audio)
            self.assertGreater(audio_info["duration_seconds"], 60)
            video = Path(temporary) / "long.mp4"
            image = Image.new("RGB", (640, 480), "navy")
            video_info = MediaEncoder.write_mp4([image], video, audio, seconds_per_image=2, fps=12)
            self.assertGreaterEqual(video_info["duration_seconds"], audio_info["duration_seconds"] - 0.2)
            self.assertTrue(any(stream["codec"] == "aac" for stream in video_info["streams"]))


@unittest.skipUnless(RUN_REAL and (ROOT / "checkpoints" / "stable-diffusion-v1-5" / "model_index.json").is_file(), "需要真实末帧延续模型")
class RealContinuityVideoTests(unittest.TestCase):
    def test_chinese_and_english_previous_frame_continuation(self) -> None:
        from models.local_server import LlamaServerSettings, LocalLlamaServerModel
        from multimodal.hub import SpecialistModelHub
        from multimodal.studio import MediaStudio
        from multimodal.language import matches_language
        model = LocalLlamaServerModel(LlamaServerSettings(
            ROOT / "checkpoints" / "llama-b12803" / "llama-server.exe",
            ROOT / "checkpoints" / "Qwen3-8B-GGUF" / "Qwen3-8B-Q4_K_M.gguf",
            context_size=2048, gpu_layers=-1, threads=8,
        ))
        model.initialize()
        model.load()
        hub = SpecialistModelHub(lambda: model.unload() or True, model.load)
        studio = MediaStudio(hub, lambda: model, ROOT / "checkpoints" / "stable-diffusion-v1-5", TTS)
        cases = [
            ("一颗发光奇点在未来城市上空形成并逐渐点亮城市", "zh"),
            ("A glowing singularity forms above a futuristic city and gradually illuminates it", "en"),
        ]
        try:
            with tempfile.TemporaryDirectory() as temporary:
                for index, (prompt, language) in enumerate(cases):
                    with self.subTest(language=language):
                        result = studio.generate_video(
                            prompt, Path(temporary) / f"continuity_{index}.mp4",
                            scene_count=2, seconds_per_scene=1, image_steps=4,
                        )
                        self.assertEqual(result["continuity"]["mode"], "previous_frame_img2img")
                        self.assertEqual(len(result["continuity"]["scores"]), 1)
                        self.assertEqual(result["narration_language"], language)
                        self.assertTrue(matches_language(result["narration"], language))
                        self.assertTrue(any(stream["codec"] == "aac" for stream in result["streams"]))
        finally:
            model.unload()


if __name__ == "__main__":
    unittest.main()
