from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from agent.types import ToolResult
from coding.writer import CodeWriter
from models.generative import BaseGenerativeModel
from multimodal.studio import MediaStudio
from tools.base import BaseTool, ToolContext
from tools.security import PathPolicy


class CodeWriteTool(BaseTool):
    name = "code_write"
    description = "本地分文件代码生成、签名契约、断点恢复、语法检查与受限运行验证"

    def __init__(
        self,
        policy: PathPolicy,
        studio: MediaStudio,
        model_provider: Callable[[], BaseGenerativeModel] | None = None,
        raw_directory: str | Path = "data/media",
        max_files: int = 12,
        max_chunks_per_file: int = 12,
        chunk_tokens: int = 1024,
        execute_tests: bool = True,
        validation_no_progress_seconds: float = 60.0,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.studio = studio
        self.model_provider = model_provider or studio.model_provider
        self.raw_directory = Path(raw_directory)
        self.max_files = max_files
        self.max_chunks_per_file = max_chunks_per_file
        self.chunk_tokens = chunk_tokens
        self.execute_tests = execute_tests
        self.validation_no_progress_seconds = validation_no_progress_seconds
        self.output_directory = policy.workspace / "code"

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        prompt = self.required_string(arguments, "prompt")
        slug = re.sub(r"[^A-Za-z0-9_]+", "_", prompt[:32]).strip("_") or "python_project"
        target = self.policy.resolve(arguments.get("path", self.output_directory / slug))
        entrypoint = arguments.get("entrypoint")
        if target.suffix.casefold() == ".py":
            entrypoint = target.name
            target = target.parent
        elif target.suffix:
            raise ValueError("代码输出路径必须是项目目录或 .py 入口文件")
        if target.exists() and not target.is_dir():
            raise ValueError("代码项目目标不是目录")
        if target.exists() and any(target.iterdir()) and not context.request_confirmation(f"代码目录 {target} 已有文件，确认覆盖同名文件？"):
            raise PermissionError("用户未确认覆盖代码目录中的文件")
        min_lines = int(arguments.get("min_lines", self._minimum_lines(prompt)))
        target_lines = max(int(arguments.get("target_lines", max(300, int(min_lines * 1.2)))), min_lines)
        with_tests = arguments.get("with_tests", True)
        if not isinstance(with_tests, bool):
            raise ValueError("with_tests 必须是布尔值")
        resume = arguments.get("resume", False)
        if not isinstance(resume, bool):
            raise ValueError("resume 必须是布尔值")
        regenerate = arguments.get("regenerate", [])
        if isinstance(regenerate, str):
            regenerate = [item.strip() for item in regenerate.split(",") if item.strip()]
        if not isinstance(regenerate, list) or not all(isinstance(item, str) for item in regenerate):
            raise ValueError("regenerate 必须是项目内文件路径数组")
        if regenerate and not resume:
            raise ValueError("局部重生成需要同时指定 resume=true")
        writer = CodeWriter(
            self.model_provider, self.raw_directory,
            max_files=self.max_files, max_chunks_per_file=self.max_chunks_per_file,
            chunk_tokens=self.chunk_tokens, execute_tests=self.execute_tests,
            validation_no_progress_seconds=self.validation_no_progress_seconds,
        )
        result = self.studio.hub.run(
            "code_generation", self.model_provider,
            lambda model: writer.write(
                prompt, target, min_lines=min_lines, target_lines=target_lines,
                language=str(arguments.get("language", "python")), with_tests=with_tests,
                progress=lambda message: (context.check_active(), context.notify(message)),
                task_id=context.metadata.get("task_id"), entrypoint=entrypoint, resume=resume,
                regenerate=regenerate,
            ),
        )
        result["formatted"] = (
            f"已生成 {result['file_count']} 个代码文件，共 {result['total_lines']} 行（有效代码 {result['meaningful_lines']} 行）。"
            f"主入口：{result['path']}；清单：{result['metadata_path']}"
        )
        return ToolResult.ok(result)

    @staticmethod
    def _minimum_lines(prompt: str) -> int:
        match = re.search(r"(?:不少于|至少|at least|minimum of)\s*(\d+)\s*(?:行|lines?)|(\d+)\s*行以上", prompt, re.IGNORECASE)
        if not match:
            return 0
        return int(match.group(1) or match.group(2))
