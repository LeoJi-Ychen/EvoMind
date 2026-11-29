from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from coding.validation import CodeValidator
from coding.writer import CodeFileSpec, CodeWriter
from models.generative import GenerationResponse
from multimodal.errors import MediaGenerationError
from tests.test_v16_production import ScriptedCodeModel


class RestrictedCodeValidationTests(unittest.TestCase):
    def test_real_unittest_execution_and_project_local_temp(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "project"
            (source / "tests").mkdir(parents=True)
            (source / "main.py").write_text(
                "def add(a, b):\n    return a + b\n\n"
                "if __name__ == '__main__':\n    print(add(1, 2))\n",
                encoding="utf-8",
            )
            (source / "tests/test_main.py").write_text(
                "import os\nimport tempfile\nimport unittest\nfrom unittest.mock import patch\nfrom main import add\n\n"
                "class TestMain(unittest.TestCase):\n"
                "    def test_add_and_temp(self):\n"
                "        self.assertEqual(add(1, 2), 3)\n"
                "        with tempfile.NamedTemporaryFile(mode='w', delete=True) as file:\n"
                "            self.assertTrue(os.path.isfile(file.name))\n"
                "        with patch('builtins.print') as mocked:\n"
                "            print('safe')\n"
                "        mocked.assert_called_once_with('safe')\n",
                encoding="utf-8",
            )
            result = CodeValidator(root / "tmp", no_progress_seconds=5).verify(source, "main.py")
            self.assertTrue(result["success"], result)
            self.assertEqual(result["smoke"]["returncode"], 0)
            self.assertEqual(result["tests"]["returncode"], 0)

    def test_real_name_error_is_not_a_completed_project(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "main.py").write_text("print(undefined_name)\n", encoding="utf-8")
            result = CodeValidator(root / "tmp", no_progress_seconds=5).verify(root, "main.py", run_tests=False)
            self.assertFalse(result["success"])
            self.assertIn("undefined_name", result["smoke"]["output_tail"])

    def test_system_command_and_unknown_dependency_are_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "main.py").write_text("import os\nos.system('echo forbidden')\n", encoding="utf-8")
            result = CodeValidator(root / "tmp", no_progress_seconds=5).verify(root, "main.py", run_tests=False)
            self.assertFalse(result["success"])
            self.assertIn("禁止操作", result["smoke"]["output_tail"])
            (root / "main.py").write_text("import unknown_external_package\n", encoding="utf-8")
            with self.assertRaises(MediaGenerationError):
                CodeValidator(root / "tmp", no_progress_seconds=5).verify(root, "main.py", run_tests=False)


class WriterExecutionTests(unittest.TestCase):
    def test_writer_executes_generated_tests(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = CodeWriter(
                lambda: ScriptedCodeModel(), root / "raw", execute_tests=True,
                validation_no_progress_seconds=5,
            ).write("Arithmetic project", root / "project")
            self.assertTrue(result["validation"]["success"])
            self.assertEqual(result["validation"]["tests"]["returncode"], 0)
            self.assertTrue(Path(result["validation"]["tests"]["log_path"]).is_file())

    def test_one_bounded_repair_must_pass_real_second_run(self) -> None:
        class RepairModel(ScriptedCodeModel):
            def generate(self, request):
                purpose = request.metadata.get("purpose")
                if purpose == "code_project_chunk" and request.metadata.get("path") == "main.py":
                    self.requests.append(request)
                    return GenerationResponse("print(undefined_name)\n<FILE_COMPLETE>", self.architecture)
                if purpose == "code_repair":
                    self.requests.append(request)
                    if request.metadata.get("path") == "main.py":
                        return GenerationResponse(
                            "def add(a, b):\n    return a + b\n\n"
                            "if __name__ == '__main__':\n    print(add(1, 2))\n", self.architecture,
                        )
                    return GenerationResponse(
                        "import unittest\nfrom main import add\n\n"
                        "class TestArithmetic(unittest.TestCase):\n"
                        "    def test_add(self):\n        self.assertEqual(add(1, 2), 3)\n", self.architecture,
                    )
                return super().generate(request)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = RepairModel()
            result = CodeWriter(
                lambda: model, root / "raw", execute_tests=True,
                validation_no_progress_seconds=5,
            ).write("Arithmetic project", root / "project")
            self.assertTrue(result["validation"]["success"])
            self.assertTrue(result["validation"]["test_repair_attempted"])
            repairs = [item for item in model.requests if item.metadata.get("purpose") == "code_repair"]
            self.assertEqual(len(repairs), 1)
            self.assertEqual(repairs[0].metadata.get("path"), "main.py")
            self.assertTrue(list((root / "raw").rglob("*_before_test_repair.txt")))

    def test_resume_reuses_matching_files_and_rejects_edits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = ScriptedCodeModel()
            writer = CodeWriter(lambda: model, root / "raw")
            result = writer.write("Arithmetic project", root / "project", task_id="initial")
            manifest_path = Path(result["metadata_path"])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["status"] = "incomplete"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            (root / "project/tests/test_main.py").unlink()
            model.requests.clear()
            resumed = writer.write(
                "Arithmetic project", root / "project", task_id="resumed", resume=True,
            )
            self.assertEqual(resumed["file_count"], 2)
            self.assertFalse(any(item.metadata.get("purpose") == "code_project_plan" for item in model.requests))
            self.assertFalse(any(item.metadata.get("path") == "main.py" for item in model.requests))
            model.requests.clear()
            writer.write(
                "Arithmetic project", root / "project", task_id="regenerate_main",
                resume=True, regenerate=["main.py"],
            )
            self.assertTrue(any(item.metadata.get("path") == "main.py" for item in model.requests))
            self.assertFalse(any(item.metadata.get("path") == "tests/test_main.py" for item in model.requests))
            (root / "project/main.py").write_text("print('user edit')\n", encoding="utf-8")
            with self.assertRaises(MediaGenerationError):
                writer.write("Arithmetic project", root / "project", task_id="edited", resume=True)

    def test_package_entrypoint_and_test_package_init(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "src").mkdir()
            (root / "src/__init__.py").write_text("", encoding="utf-8")
            (root / "src/cli.py").write_text(
                "from .logic import add\n\n"
                "if __name__ == '__main__':\n    print(add(1, 2))\n", encoding="utf-8",
            )
            (root / "src/logic.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            result = CodeValidator(root / "tmp", 5).verify(root, "src/cli.py", run_tests=False)
            self.assertTrue(result["success"], result)
            CodeWriter._validate_file(CodeFileSpec("tests/__init__.py", "package marker", ""), "")

    def test_temp_path_failure_only_repairs_test_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "src").mkdir()
            (root / "tests").mkdir()
            for path in ("src/manager.py", "src/cli.py", "tests/test_manager.py", "main.py"):
                (root / path).write_text("", encoding="utf-8")
            specifications = [
                CodeFileSpec("src/manager.py", "core", "TodoManager"),
                CodeFileSpec("src/cli.py", "cli", "CLI"),
                CodeFileSpec("tests/test_manager.py", "tests", "test_manager"),
                CodeFileSpec("main.py", "entry", "main", entrypoint=True),
            ]
            failure = (
                f'File "{root / "tests/test_manager.py"}", line 1\n'
                f'File "{root / "src/manager.py"}", line 1\n'
                "ValueError: test_todos.json is not in the subpath of validation_temp"
            )
            self.assertEqual(
                CodeWriter._repair_targets(root, specifications, failure),
                {"tests/test_manager.py"},
            )

    def test_duplicate_core_class_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "manager.py").write_text("class TodoManager:\n    pass\n", encoding="utf-8")
            (root / "cli.py").write_text("class TodoManager:\n    pass\n", encoding="utf-8")
            with self.assertRaises(MediaGenerationError) as error:
                CodeValidator(root / "tmp", 5).verify(root, "cli.py", run_tests=False)
            self.assertEqual(error.exception.stage, "code_duplicate_interface")

    def test_weakening_tests_is_rejected(self) -> None:
        before = "def test_value():\n    assert value == 1\n"
        after = "def test_value():\n    pass\n"
        with self.assertRaises(MediaGenerationError):
            CodeWriter._preserve_test_strength(CodeFileSpec("tests/test_value.py", "test", "test_value"), before, after)
        with self.assertRaises(MediaGenerationError):
            CodeWriter._preserve_test_strength(
                CodeFileSpec("tests/test_value.py", "test", "test_value"), before,
                "def test_value():\n    assert True\n",
            )


if __name__ == "__main__":
    unittest.main()
