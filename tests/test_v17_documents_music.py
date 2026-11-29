from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from multimodal.encoder import MediaEncoder
from multimodal.hub import SpecialistModelHub
from multimodal.music import MusicAnalyzer

from documents.reader import DocumentReader
from documents.writer import DocumentWriter
from tools.base import ToolContext
from tools.document_tools import DocumentReadTool, DocumentWriteTool
from tools.security import PathPolicy


class OfficeDocumentTests(unittest.TestCase):
    def test_docx_pdf_xlsx_roundtrip_and_formula_protection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            writer = DocumentWriter()
            content = {
                "title": "EvoMind 项目报告",
                "paragraphs": [{"heading": "概述", "text": "本地生成，支持中文。"}],
                "tables": [{"name": "参数", "rows": [["名称", "值"], ["速度", 2], ["公式", "=1+1"]]}],
            }
            for suffix in ("docx", "pdf", "xlsx"):
                with self.subTest(suffix=suffix):
                    path = root / f"report.{suffix}"
                    result = writer.write(content, path)
                    self.assertTrue(path.is_file())
                    self.assertTrue(Path(result["metadata_path"]).is_file())
                    self.assertIn("EvoMind 项目报告", result["text"])
                    self.assertIn("本地生成", result["text"])
            from openpyxl import load_workbook
            workbook = load_workbook(root / "report.xlsx", data_only=True)
            sheet = workbook["参数"]
            self.assertTrue(str(sheet["B3"].value).startswith("'"))
            self.assertEqual(sheet["B3"].data_type, "s")
            workbook.close()

    def test_tools_write_and_read_real_document(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            policy = PathPolicy(root / "workspace", [root / "workspace"])
            writer = DocumentWriteTool(policy, lambda: self.fail("直接提供正文时不应调用模型"))
            output = writer.run({
                "path": "report.docx", "title": "测试文档",
                "content": {"paragraphs": [{"heading": "说明", "text": "这是真实 DOCX 内容。"}]},
            }, ToolContext())
            self.assertTrue(output.success, output.error)
            reader = DocumentReadTool(policy, None, None)
            result = reader.run({"path": "report.docx"}, ToolContext())
            self.assertTrue(result.success, result.error)
            self.assertIn("这是真实 DOCX 内容", result.data["text"])
            denied = writer.run({"path": "../outside.docx", "content": "bad"}, ToolContext())
            self.assertFalse(denied.success)

    def test_document_tools_generate_and_read_pdf_excel(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            policy = PathPolicy(root / "workspace", [root / "workspace"])
            for suffix in ("pdf", "xlsx"):
                with self.subTest(suffix=suffix):
                    writer = DocumentWriteTool(policy, lambda: self.fail("直接正文不应调用模型"))
                    result = writer.run({
                        "path": f"workspace/documents/report.{suffix}", "format": suffix,
                        "title": "EvoMind 报告", "content": "离线生成并回读",
                    }, ToolContext())
                    self.assertTrue(result.success, result.error)
                    self.assertGreater(result.data["validation"]["text_characters"], 0)
                    reader = DocumentReadTool(policy, None, None)
                    content = reader.run({"path": f"workspace/documents/report.{suffix}"}, ToolContext())
                    self.assertTrue(content.success, content.error)
                    self.assertIn("离线生成并回读", content.data["text"])

    def test_document_semantic_route_has_no_missing_path_dependency(self) -> None:
        from decision.semantic_policy import SemanticPolicy
        from perception.semantic import SemanticAnalysis
        route = SemanticPolicy({}).route(
            SemanticAnalysis(
                "创建 PDF", "document_write", 0.97,
                arguments={"path": "workspace/documents/report.pdf", "content": "测试"},
            ), ["document_write"],
        )
        self.assertEqual(route.intent, "tool:document_write")
        self.assertEqual(route.parameters["format"], "pdf")

    def test_pdf_ocr_is_local_and_optional(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "scan.pdf"
            DocumentWriter().write("这是一页扫描文本", path)
            class Vision:
                def analyze_image(self, image_path, prompt):
                    self.path = image_path
                    return "扫描文字"
            class Hub:
                def run(self, name, loader, operation):
                    return operation(Vision())
            class EmptyPage:
                def extract_text(self):
                    return ""
            class EmptyReader:
                is_encrypted = False
                pages = [EmptyPage()]
            reader = DocumentReader(Hub(), Path("local-vision"))
            with patch("pypdf.PdfReader", return_value=EmptyReader()):
                result = reader.read(path, ocr=True)
            self.assertIn("扫描文字", result["text"])
            self.assertEqual(result["pages"][0]["method"], "ocr")


class MusicAnalysisTests(unittest.TestCase):
    def test_real_audio_features_and_bounded_reading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            rate = 44100
            time = np.arange(rate * 4, dtype=np.float32) / rate
            samples = np.zeros_like(time)
            for start in np.arange(0.0, 4.0, 0.5):
                samples += (time >= start) * np.exp(-np.maximum(time - start, 0) / 0.03) * 0.4
            samples = samples.astype(np.float32)
            path = root / "beat.wav"
            import soundfile as sf
            sf.write(path, samples, rate)
            analyzer = MusicAnalyzer(SpecialistModelHub(lambda: False, lambda: None), root / "missing")
            result = analyzer.analyze(path)
            self.assertEqual(result["semantic"]["backend"], "unavailable")
            self.assertGreater(result["features"]["onset_count"], 0)
            self.assertIsNotNone(result["features"]["tempo_bpm"])
            self.assertAlmostEqual(result["features"]["tempo_bpm"], 120.0, delta=10.0)
            audio, _ = MediaEncoder.read_audio(path, 44100, max_seconds=0.5)
            self.assertLessEqual(len(audio), rate // 2)

    def test_clap_protocol_and_local_embedding(self) -> None:
        import torch
        class Processor:
            def __call__(self, text=None, audios=None, **kwargs):
                if text is not None:
                    return {"input_ids": torch.ones((1, 2), dtype=torch.long)}
                return {"input_features": torch.ones((1, 2), dtype=torch.float32)}
        class Model:
            logit_scale = torch.tensor(0.0)
            def get_text_features(self, **kwargs):
                return torch.tensor([[1.0, 0.0]])
            def get_audio_features(self, **kwargs):
                return torch.tensor([[0.0, 1.0]])
        with tempfile.TemporaryDirectory() as temporary:
            analyzer = MusicAnalyzer(SpecialistModelHub(lambda: False, lambda: None), Path("missing"), temporary)
            analyzer.model = Model()
            analyzer.processor = Processor()
            analyzer.dtype = torch.float32
            result = analyzer._semantic(np.full(48000, 0.01, dtype=np.float32), 48000, ["pop music"])
            self.assertEqual(result["window_count"], 1)
            self.assertEqual(result["genre_candidates"][0]["label"], "pop music")
            embedding = np.load(result["embedding_path"])
            self.assertEqual(embedding.shape, (2,))
            self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0, places=5)

    def test_key_profile_is_explicit_candidate(self) -> None:
        chroma = np.array([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32)
        result = MusicAnalyzer._key(chroma)
        self.assertEqual(result["name"], "C major")
        self.assertEqual(result["method"], "chroma_profile_correlation")


class MusicProductionTests(unittest.TestCase):
    def test_procedural_music_is_real_non_silent_mp3_not_tts(self) -> None:
        from multimodal.studio import MediaStudio
        from tools.music_tools import MusicGenerateTool
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            policy = PathPolicy(root / "workspace", [root / "workspace"])
            studio = MediaStudio(
                SpecialistModelHub(lambda: False, lambda: None),
                lambda: self.fail("程序化音乐不应调用语言模型"),
                root / "image", root / "tts",
            )
            result = MusicGenerateTool(policy, studio).run({
                "prompt": "轻快的爵士配乐", "duration": 1.2,
                "path": "workspace/media/jazz.mp3",
            }, ToolContext())
            self.assertTrue(result.success, result.error)
            self.assertEqual(result.data["backend"], "procedural")
            self.assertEqual(result.data["requested_backend"], "auto")
            samples, rate = MediaEncoder.read_audio(root / "workspace/media/jazz.mp3")
            self.assertGreater(float(np.sqrt(np.mean(samples**2))), 0.001)
            self.assertAlmostEqual(len(samples) / rate, 1.2, delta=0.08)
            self.assertIn("不是", result.data["notice"])

    def test_neural_backend_refuses_incomplete_weights(self) -> None:
        from multimodal.music_generation import StableAudioGenerator
        from multimodal.studio import MediaStudio
        from multimodal.errors import MediaGenerationError
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "model").mkdir()
            (root / "model/model_index.json").write_text("{}", encoding="utf-8")
            studio = MediaStudio(
                SpecialistModelHub(lambda: False, lambda: None), lambda: None,
                root / "image", root / "tts", music_model_path=root / "model",
            )
            with self.assertRaises(MediaGenerationError) as error:
                studio.generate_music("test", root / "output.mp3", backend="neural")
            self.assertEqual(error.exception.code, "MUSIC_GENERATION_UNAVAILABLE")
            self.assertFalse((root / "output.mp3").exists())
            self.assertFalse(StableAudioGenerator(root / "model").available)

    def test_stable_audio_segment_protocol_and_stereo_encoding(self) -> None:
        import torch
        from types import SimpleNamespace
        from multimodal.music_generation import StableAudioGenerator
        class Pipeline:
            projection_model = SimpleNamespace(config=SimpleNamespace(max_value=0.75))
            vae = SimpleNamespace(sampling_rate=8000)
            def __call__(self, **kwargs):
                seconds = kwargs["audio_end_in_s"]
                count = round(seconds * 8000)
                time = np.arange(count, dtype=np.float32) / 8000
                wave = np.stack((0.1 * np.sin(2 * np.pi * 220 * time), 0.1 * np.sin(2 * np.pi * 440 * time)))
                kwargs["callback"](0, 10, None)
                return SimpleNamespace(audios=torch.from_numpy(wave[None]))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            generator = StableAudioGenerator(root / "model")
            generator.pipeline = Pipeline()
            result = generator.generate("test", root / "music.mp3", 1.25, steps=10)
            self.assertEqual(result["channels"], 2)
            self.assertEqual(len(result["segments"]), 2)
            self.assertAlmostEqual(result["duration_seconds"], 1.25, delta=0.05)
            self.assertTrue((root / "music.mp3").is_file())

    def test_music_routing_and_registered_tool(self) -> None:
        from decision.semantic_policy import SemanticPolicy
        from perception.semantic import SemanticAnalysis
        from tests.helpers import make_config
        from agent.core import LocalAgent
        policy = SemanticPolicy({})
        analysis = SemanticAnalysis("生成一首10秒的音乐", "music_generate", 0.97, arguments={"prompt": "生成一首10秒的音乐"})
        route = policy.route(analysis, ["music_generate"])
        self.assertEqual(route.intent, "music_generate")
        self.assertEqual(route.parameters["duration"], 10.0)
        procedural = policy._normalize_arguments(
            "music_generate", "music_generate", {"prompt": "生成1秒音乐，使用程序化合成"},
        )
        self.assertEqual(procedural["backend"], "procedural")
        self.assertEqual(procedural["duration"], 1.0)
        self.assertEqual(policy.explicit_media_tool("生成一首音乐"), "music_generate")
        with tempfile.TemporaryDirectory() as temporary:
            agent = LocalAgent(make_config(Path(temporary)))
            try:
                self.assertIn("music_analyze", agent.tools.names())
                self.assertIn("music_generate", agent.tools.names())
            finally:
                agent.close()


if __name__ == "__main__":
    unittest.main()
