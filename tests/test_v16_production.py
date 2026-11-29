from __future__ import annotations

import ast
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from coding.writer import CodeFileSpec, CodeWriter
from models.deployment import download_file, safe_extract_zip
from models.generative import BaseGenerativeModel, GenerationResponse
from multimodal.errors import MediaGenerationError


class ScriptedCodeModel(BaseGenerativeModel):
    architecture = "test_coder"

    def __init__(self, repeat: bool = False) -> None:
        super().__init__()
        self.repeat = repeat
        self.requests = []

    def predict(self, request):
        raise NotImplementedError

    def generate(self, request):
        self.requests.append(request)
        purpose = request.metadata.get("purpose")
        if purpose in {"code_project_plan", "code_project_plan_repair"}:
            return GenerationResponse(json.dumps({
                "project_name": "demo", "entrypoint": "main.py",
                "files": [
                    {"path": "main.py", "purpose": "CLI and arithmetic", "public_interfaces": "add"},
                    *([] if self.repeat else [{"path": "tests/test_main.py", "purpose": "unit tests", "public_interfaces": "test_add"}]),
                ],
            }), self.architecture)
        if self.repeat:
            return GenerationResponse("print('repeat')", self.architecture)
        if request.metadata.get("path") == "tests/test_main.py":
            return GenerationResponse(
                "import unittest\nfrom main import add\n\n"
                "class TestArithmetic(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(1, 2), 3)\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n<FILE_COMPLETE>",
                self.architecture,
            )
        return GenerationResponse(
            "def add(left, right):\n"
            "    return left + right\n\n"
            "if __name__ == '__main__':\n"
            "    print(add(1, 2))\n<FILE_COMPLETE>",
            self.architecture,
        )


class CodeWriterTests(unittest.TestCase):
    def test_project_files_manifest_and_syntax_are_real(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = ScriptedCodeModel()
            result = CodeWriter(lambda: model, root / "raw").write(
                "Create a small arithmetic CLI with tests", root / "project", with_tests=True,
            )
            self.assertEqual(result["file_count"], 2)
            self.assertEqual(result["validation"]["python_ast"], "passed")
            self.assertTrue(Path(result["path"]).is_file())
            self.assertTrue(Path(result["metadata_path"]).is_file())
            ast.parse((root / "project" / "main.py").read_text(encoding="utf-8"))
            manifest = json.loads((root / "project" / "code_project.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["validation"]["execution"], "not_run")
            self.assertTrue(list((root / "raw").rglob("plan.json")))

    def test_repeated_chunk_is_not_accepted_as_progress(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(MediaGenerationError) as error:
                CodeWriter(lambda: ScriptedCodeModel(repeat=True), root / "raw").write(
                    "Create a project", root / "project", with_tests=False,
                )
            self.assertEqual(error.exception.code, "CODE_GENERATION_INCOMPLETE")
            manifest = json.loads((root / "project" / "code_project.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "incomplete")

    def test_syntax_repair_runs_before_accepting_completion(self) -> None:
        class RepairModel(ScriptedCodeModel):
            def generate(self, request):
                if request.metadata.get("purpose") == "code_repair":
                    self.requests.append(request)
                    return GenerationResponse(
                        "def add(left, right):\n    return left + right\n", self.architecture,
                    )
                if request.metadata.get("purpose") == "code_project_chunk" and request.metadata.get("path") == "main.py":
                    return GenerationResponse(
                        "def add(left, right)\n    return left + right\n<FILE_COMPLETE>", self.architecture,
                    )
                return super().generate(request)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = RepairModel()
            result = CodeWriter(lambda: model, root / "raw").write(
                "Create an arithmetic project", root / "project", with_tests=False,
            )
            self.assertEqual(result["validation"]["python_ast"], "passed")
            self.assertTrue(any(request.metadata.get("purpose") == "code_repair" for request in model.requests))
            self.assertTrue(list((root / "raw").rglob("*_repair.txt")))
            ast.parse(Path(result["path"]).read_text(encoding="utf-8"))
        self.assertTrue(CodeWriter._code_fragment("    return value\n").startswith("    return"))

    def test_missing_marker_uses_bounded_completion_check(self) -> None:
        class QuietModel(ScriptedCodeModel):
            def generate(self, request):
                purpose = request.metadata.get("purpose")
                if purpose == "code_project_chunk" and request.metadata.get("path") == "main.py":
                    self.requests.append(request)
                    return GenerationResponse("def add(left, right):\n    return left + right\n", self.architecture)
                if purpose == "code_project_chunk":
                    self.requests.append(request)
                    return GenerationResponse(
                        "def test_add():\n    assert add(1, 2) == 3\n", self.architecture,
                    )
                if purpose == "code_completion_check":
                    self.requests.append(request)
                    return GenerationResponse("<FILE_COMPLETE>", self.architecture)
                return super().generate(request)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = QuietModel()
            result = CodeWriter(lambda: model, root / "raw", max_chunks_per_file=3).write(
                "Create an arithmetic project", root / "project", with_tests=False,
            )
            self.assertTrue(Path(result["path"]).is_file())
            purposes = [item.metadata.get("purpose") for item in model.requests]
            self.assertIn("code_completion_check", purposes, purposes)
            self.assertNotIn("code_finalize", purposes)

    def test_chunk_limit_requests_one_compact_final_file(self) -> None:
        class FinalizeModel(ScriptedCodeModel):
            def generate(self, request):
                purpose = request.metadata.get("purpose")
                if purpose == "code_project_chunk":
                    self.requests.append(request)
                    return GenerationResponse("def unfinished(value):\n    return value + ", self.architecture)
                if purpose == "code_finalize":
                    self.requests.append(request)
                    return GenerationResponse("def unfinished(value):\n    return value + 1\n", self.architecture)
                return super().generate(request)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = FinalizeModel()
            result = CodeWriter(lambda: model, root / "raw", max_chunks_per_file=2).write(
                "Create an arithmetic project", root / "project", with_tests=False,
            )
            ast.parse(Path(result["path"]).read_text(encoding="utf-8"))
            finalizations = [
                item for item in model.requests
                if item.metadata.get("purpose") == "code_finalize" and item.metadata.get("path") == "main.py"
            ]
            self.assertEqual(len(finalizations), 1)
            self.assertTrue(list((root / "raw").rglob("*_finalize.txt")))

    def test_incomplete_finalize_is_not_accepted_or_retried_forever(self) -> None:
        class BadFinalizeModel(ScriptedCodeModel):
            def generate(self, request):
                if request.metadata.get("purpose") in {"code_project_chunk", "code_finalize", "code_repair"}:
                    self.requests.append(request)
                    return GenerationResponse("def unfinished(value):\n    return value + ", self.architecture)
                return super().generate(request)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = BadFinalizeModel()
            with self.assertRaises(MediaGenerationError) as error:
                CodeWriter(lambda: model, root / "raw", max_chunks_per_file=1).write(
                    "Create an arithmetic project", root / "project", with_tests=False,
                )
            self.assertEqual(error.exception.code, "CODE_GENERATION_INCOMPLETE")
            self.assertEqual(sum(item.metadata.get("purpose") == "code_finalize" for item in model.requests), 1)

    def test_oversized_incomplete_file_uses_finalize_not_unbounded_repair(self) -> None:
        model = ScriptedCodeModel()
        writer = CodeWriter(lambda: model)
        code = "def broken():\n    print('start')\n" + "    print(\n" * 2000
        finalized, _ = writer._finish_file(model, CodeFileSpec("main.py", "arithmetic", "add"), code, 3)
        ast.parse(finalized)
        purposes = [item.metadata.get("purpose") for item in model.requests]
        self.assertIn("code_finalize", purposes)
        self.assertNotIn("code_repair", purposes)

    def test_docstrings_comments_and_missing_interfaces_do_not_pass(self) -> None:
        code = "def add(left, right):\n    '''line one\n    line two'''\n    # comment\n    return left + right\n"
        self.assertEqual(CodeWriter._meaningful_lines(code), 2)
        tree = ast.parse(code)
        self.assertEqual(CodeWriter._missing_interfaces("add, subtract functions", tree), ["subtract"])
        with self.assertRaises(MediaGenerationError):
            CodeWriter._validate_file(CodeFileSpec("main.py", "arithmetic", "add, subtract functions"), code)

    def test_later_file_receives_actual_dependency_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = ScriptedCodeModel()
            CodeWriter(lambda: model, root / "raw").write("Arithmetic project", root / "project")
            test_request = next(item for item in model.requests if item.metadata.get("path") == "tests/test_main.py")
            self.assertIn("def add(left, right):", test_request.prompt)
            self.assertIn("不得重新定义", test_request.prompt)

    def test_minimum_lines_is_not_faked(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(MediaGenerationError) as error:
                CodeWriter(lambda: ScriptedCodeModel(), root / "raw").write(
                    "Create a project with at least 300 lines", root / "project",
                    min_lines=300, with_tests=False,
                )
            self.assertEqual(error.exception.code, "CODE_GENERATION_INCOMPLETE")


class DeploymentTests(unittest.TestCase):
    def test_local_download_hash_and_zip_path_safety(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.bin"
            source.write_bytes(b"local-test-data")
            target = root / "nested" / "model.bin"
            download_file(source.as_uri(), target, hashlib.sha256(b"local-test-data").hexdigest())
            self.assertEqual(target.read_bytes(), b"local-test-data")
            archive = root / "safe.zip"
            with zipfile.ZipFile(archive, "w") as package:
                package.writestr("folder/main.txt", "ok")
            safe_extract_zip(archive, root / "out")
            self.assertEqual((root / "out" / "folder" / "main.txt").read_text(), "ok")
            unsafe = root / "unsafe.zip"
            with zipfile.ZipFile(unsafe, "w") as package:
                package.writestr("../escape.txt", "bad")
            with self.assertRaises(ValueError):
                safe_extract_zip(unsafe, root / "unsafe-out")
            self.assertFalse((root / "escape.txt").exists())


class MediaVerificationTests(unittest.TestCase):
    def test_decoded_image_must_match_requested_dimensions(self) -> None:
        from agent.core import LocalAgent
        from agent.types import StepRecord, TaskResult, TaskStatus, ToolResult
        from PIL import Image
        from tests.helpers import make_config
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            agent = LocalAgent(make_config(root))
            path = root / "workspace/media/check.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 32), "blue").save(path)
            result = TaskResult("check", "生成图片", TaskStatus.SUCCESS, "done", steps=[StepRecord(
                "step_1", "image_generate", {"width": 64, "height": 64},
                attempts=[ToolResult.ok({"path": str(path)})],
            )])
            try:
                agent._verify_media_action(result)
                self.assertEqual(result.status, TaskStatus.FAILED)
                self.assertIn("dimension_error", result.metadata)
                result.steps[0].arguments["height"] = 32
                result.status = TaskStatus.SUCCESS
                agent._verify_media_action(result)
                self.assertEqual(result.status, TaskStatus.SUCCESS)
                self.assertTrue(result.metadata["media_verification"]["verified"])
                result.steps[0].arguments["path"] = str(root / "workspace/media/expected.png")
                agent._verify_media_action(result)
                self.assertEqual(result.status, TaskStatus.FAILED)
                self.assertIn("path_error", result.metadata)
            finally:
                agent.close()


class TimelineTests(unittest.TestCase):
    def test_scene_audio_is_placed_at_actual_time_offsets(self) -> None:
        from multimodal.encoder import MediaEncoder
        from multimodal.timeline import TimelineMixer
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            rate = 44100
            paths = []
            for index, frequency in enumerate((220.0, 440.0), 1):
                samples = (0.2 * np.sin(2 * np.pi * frequency * np.arange(rate // 4) / rate)).astype(np.float32)
                path = root / f"scene_{index}.mp3"
                MediaEncoder.write_mp3(samples, rate, path)
                paths.append(path)
            result = TimelineMixer.mix([
                {"scene_id": "scene_1", "audio_path": paths[0], "start_seconds": 0.0},
                {"scene_id": "scene_2", "audio_path": paths[1], "start_seconds": 0.5},
            ], root / "mixed.mp3", 1.0)
            self.assertEqual(result["alignment"], "per_scene_audio_timeline")
            self.assertFalse(any(track["trimmed"] for track in result["tracks"]))
            audio, _ = MediaEncoder.read_audio(root / "mixed.mp3")

            def dominant(start, end):
                segment = audio[int(start * rate):int(end * rate)]
                segment = segment - segment.mean()
                spectrum = np.abs(np.fft.rfft(segment))
                frequencies = np.fft.rfftfreq(len(segment), 1 / rate)
                return float(frequencies[int(np.argmax(spectrum))])

            self.assertLess(abs(dominant(0.05, 0.2) - 220.0), 12.0)
            self.assertLess(abs(dominant(0.55, 0.7) - 440.0), 12.0)
            silence = audio[int(0.3 * rate):int(0.45 * rate)]
            self.assertLess(float(np.sqrt(np.mean(silence**2))), 0.005)

    def test_drama_scene_tracks_are_mixed_and_encoded(self) -> None:
        from multimodal.drama import DramaPlan, DramaProducer, DramaScene
        from multimodal.encoder import MediaEncoder
        from tests.test_v15_drama import FakeClipBackend
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            rate = 44100
            paths = []
            for index, frequency in enumerate((220.0, 440.0), 1):
                path = root / f"voice_{index}.mp3"
                MediaEncoder.write_mp3(0.1 * np.sin(2 * np.pi * frequency * np.arange(rate // 4) / rate).astype(np.float32), rate, path)
                paths.append(str(path))
            scenes = [
                DramaScene("scene_1", "first", "first motion", audio_path=paths[0], audio_start=0.0, audio_duration=0.25),
                DramaScene("scene_2", "second", "second motion", audio_path=paths[1], audio_start=1.125, audio_duration=0.25),
            ]
            result = DramaProducer(FakeClipBackend()).produce(DramaPlan("sync", "sync test", "same world", scenes), root / "sync.mp4")
            self.assertEqual(result["scene_count"], 2)
            self.assertEqual(result["audio_timeline"][1]["start_seconds"], 1.125)
            self.assertAlmostEqual(result["duration_seconds"], 2.25, delta=0.06)
            self.assertTrue(any(stream["codec"] == "aac" for stream in result["streams"]))

    def test_storyboard_accepts_per_scene_durations(self) -> None:
        from multimodal.encoder import MediaEncoder
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            output = MediaEncoder.write_mp4(
                [Image.new("RGB", (64, 64), "red"), Image.new("RGB", (64, 64), "blue")],
                root / "durations.mp4", seconds_per_image=[0.2, 0.4], fps=8,
            )
            self.assertGreaterEqual(output["duration_seconds"], 0.55)
            self.assertLess(output["duration_seconds"], 1.0)
            with self.assertRaises(ValueError):
                MediaEncoder.write_mp4([Image.new("RGB", (64, 64), "red")], root / "bad.mp4", seconds_per_image=[1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
