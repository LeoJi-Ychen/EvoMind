from __future__ import annotations

from pathlib import Path
from typing import Callable

from agent.types import ToolResult
from documents.reader import DocumentReader
from documents.writer import DocumentWriter
from models.generative import BaseGenerativeModel
from multimodal.hub import SpecialistModelHub
from tools.base import BaseTool, ToolContext
from tools.security import PathPolicy


class DocumentReadTool(BaseTool):
    name = "document_read"
    description = "读取本地 DOCX、PDF、XLSX、XLSM、XLS，支持可选的扫描 PDF 本地 OCR"

    def __init__(self, policy: PathPolicy, hub: SpecialistModelHub, vision_model_path: Path) -> None:
        super().__init__()
        self.policy = policy
        self.reader = DocumentReader(hub, vision_model_path)

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        path = self.policy.resolve(self.required_string(arguments, "path"), must_exist=True)
        if path.suffix.casefold() not in {".docx", ".pdf", ".xlsx", ".xlsm", ".xls"}:
            raise ValueError("不支持的文档格式")
        if not path.is_file():
            raise ValueError("文档路径不是文件")
        ocr = arguments.get("ocr", False)
        if not isinstance(ocr, bool):
            raise ValueError("ocr 必须是布尔值")
        result = self.reader.read(
            path, ocr=ocr, max_pages=int(arguments.get("max_pages", 8)),
            max_rows=int(arguments.get("max_rows", 200)),
            max_chars=int(arguments.get("max_chars", 200_000)),
        )
        return ToolResult.ok(result)


class DocumentWriteTool(BaseTool):
    name = "document_write"
    description = "生成并回读验证本地 DOCX、PDF、XLSX、XLSM 结构化文档"

    def __init__(self, policy: PathPolicy, model_provider: Callable[[], BaseGenerativeModel]) -> None:
        super().__init__()
        self.policy = policy
        self.writer = DocumentWriter(model_provider)
        self.output_directory = policy.workspace / "documents"

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        suffix = str(arguments.get("format", "docx")).casefold().lstrip(".")
        if suffix not in {"docx", "pdf", "xlsx", "xlsm"}:
            raise ValueError("仅支持生成 DOCX、PDF、XLSX、XLSM")
        path = self.policy.resolve(arguments.get("path", self.output_directory / f"document.{suffix}"))
        if path.suffix.casefold() != f".{suffix}":
            raise ValueError("输出文件后缀必须与 format 一致")
        if path.exists() and not context.request_confirmation(f"确认覆盖文档 {path.name}？"):
            raise PermissionError("用户未确认覆盖文档")
        content = arguments.get("content")
        if content is None:
            content = self.writer.compose(self.required_string(arguments, "prompt"))
        result = self.writer.write(content, path, arguments.get("title"))
        return ToolResult.ok(result)
