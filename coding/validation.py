from __future__ import annotations

import ast
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from multimodal.errors import MediaGenerationError


class CodeValidator:
    BLOCKED_IMPORTS = {
        "ctypes", "subprocess", "multiprocessing", "socket", "shutil", "ssl", "asyncio",
        "http", "urllib", "requests", "webbrowser", "ftplib", "telnetlib", "smtplib", "xmlrpc",
        "venv", "ensurepip", "pip",
    }

    def __init__(self, temp_root: str | Path = "data/tmp", no_progress_seconds: float = 60.0) -> None:
        self.temp_root = Path(temp_root)
        self.no_progress_seconds = no_progress_seconds

    def verify(
        self, source: str | Path, entrypoint: str, run_tests: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        source = Path(source).resolve()
        files = self._inspect(source)
        self.temp_root.mkdir(parents=True, exist_ok=True)
        if not 1 <= self.no_progress_seconds <= 600:
            raise ValueError("代码验证无输出阈值必须位于 1 到 600 秒")
        report: dict[str, Any] = {
            "success": False, "source": str(source), "python_files": len(files),
            "scope": "标准库静态检查、回环/外网禁用、项目内临时目录及审计钩子；不是完整操作系统沙箱",
        }
        with tempfile.TemporaryDirectory(prefix="code_validation_", dir=self.temp_root) as temporary:
            smoke = source / entrypoint
            if smoke.is_file() and re.search(r"\binput\s*\(", smoke.read_text(encoding="utf-8")):
                report["smoke"] = {"status": "skipped", "reason": "交互式入口需要用户提供测试输入"}
            elif smoke.is_file():
                if progress:
                    progress("在受限本地进程验证 CLI 入口")
                report["smoke"] = self._run(source, temporary, "smoke", entrypoint, progress)
                if report["smoke"]["returncode"] != 0:
                    report["error"] = "CLI 入口实际运行失败"
                    return report
            if run_tests:
                if progress:
                    progress("在受限本地进程运行生成的 unittest 测试")
                report["tests"] = self._run(source, temporary, "tests", entrypoint, progress)
                if report["tests"]["returncode"] != 0:
                    report["error"] = "生成的单元测试实际失败"
                    return report
            else:
                report["tests"] = {"status": "not_generated"}
        report["success"] = True
        return report

    def _inspect(self, source: Path) -> list[Path]:
        files = sorted(source.rglob("*.py"))
        if not files or len(files) > 64:
            raise MediaGenerationError("CODE_VALIDATION_FAILED", "项目 Python 文件为空或超过 64 个", "code_validation")
        modules = {path.stem for path in files} | {"tests", "__future__"}
        modules.update(path.name for path in source.iterdir() if path.is_dir())
        allowed = set(sys.stdlib_module_names) - self.BLOCKED_IMPORTS
        class_definitions: dict[str, Path] = {}
        for path in files:
            try:
                path.resolve().relative_to(source)
            except ValueError as exc:
                raise MediaGenerationError("CODE_PATH_INVALID", f"代码文件符号链接越界：{path}", "code_validation") from exc
            if path.stat().st_size > 1_000_000:
                raise MediaGenerationError("CODE_VALIDATION_FAILED", f"代码文件过大：{path.name}", "code_validation")
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                else:
                    names = []
                for name in names:
                    root = name.partition(".")[0]
                    if root not in allowed and root not in modules:
                        raise MediaGenerationError(
                            "CODE_VALIDATION_FAILED",
                            f"{path.name} 导入未批准的依赖 {name}；不会自动安装或执行该依赖",
                            "code_import_validation",
                        )
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "compile"}:
                    raise MediaGenerationError(
                        "CODE_VALIDATION_FAILED", f"{path.name} 使用动态代码执行 {node.func.id}，拒绝验证",
                        "code_execution_validation",
                    )
            if "tests" not in path.relative_to(source).parts:
                for class_node in (node for node in tree.body if isinstance(node, ast.ClassDef)):
                    previous = class_definitions.get(class_node.name)
                    if previous is not None:
                        raise MediaGenerationError(
                            "CODE_VALIDATION_FAILED",
                            f"{path.name} 重复定义了 {previous.name} 中的 {class_node.name}；必须导入复用",
                            "code_duplicate_interface",
                        )
                    class_definitions[class_node.name] = path
        return files

    def _run(
        self, source: Path, temporary: str, mode: str, entrypoint: str,
        progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        log_path = source / f"validation_{mode}.log"
        environment = {
            key: os.environ[key] for key in ("SystemRoot", "WINDIR", "PATH") if key in os.environ
        }
        environment.update({
            "TMP": temporary, "TEMP": temporary, "TMPDIR": temporary,
            "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        })
        command = [
            sys.executable, "-X", "utf8", "-I", str(Path(__file__).with_name("validation_runner.py")),
            str(source), temporary, mode, entrypoint,
        ]
        process = subprocess.Popen(
            command, cwd=temporary, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        lines: queue.Queue[str | None] = queue.Queue()

        def read_output() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                lines.put(line)
            lines.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        output: list[str] = []
        last_progress = time.monotonic()
        timed_out = False
        try:
            while True:
                try:
                    line = lines.get(timeout=min(1.0, self.no_progress_seconds))
                except queue.Empty:
                    line = ""
                if line is None:
                    break
                if line:
                    output.append(line)
                    last_progress = time.monotonic()
                    if progress and line.strip():
                        progress(f"代码验证 {mode}：{line.strip()[:180]}")
                if process.poll() is not None and lines.empty():
                    break
                if time.monotonic() - last_progress > self.no_progress_seconds:
                    timed_out = True
                    process.kill()
                    process.wait(timeout=5)
                    break
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            if process.stdout is not None:
                process.stdout.close()
            reader.join(timeout=2)
        log_path.write_text("".join(output), encoding="utf-8")
        if timed_out:
            raise MediaGenerationError(
                "CODE_VALIDATION_FAILED",
                f"生成代码验证连续 {self.no_progress_seconds} 秒没有输出进展，已终止验证进程；日志：{log_path}",
                "code_validation_stalled",
            )
        return {
            "mode": mode, "returncode": process.returncode, "log_path": str(log_path),
            "output_tail": "".join(output)[-6000:], "no_progress_limit_seconds": self.no_progress_seconds,
            "execution": "restricted_python_subprocess_not_shell",
        }
