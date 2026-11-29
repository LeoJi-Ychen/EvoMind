from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable
from xml.sax.saxutils import escape

from models.generative import BaseGenerativeModel, GenerationRequest
from multimodal.errors import MediaGenerationError
from documents.reader import DocumentReader


class DocumentWriter:
    def __init__(self, model_provider: Callable[[], BaseGenerativeModel] | None = None) -> None:
        self.model_provider = model_provider

    def compose(self, prompt: str) -> dict[str, Any]:
        if self.model_provider is None:
            raise ValueError("未提供正文，也没有可用的本地生成模型")
        prompt_text = (
            f"根据用户要求生成结构化文档内容：{prompt}\n"
            "只输出 JSON 对象：{\"title\":\"...\",\"paragraphs\":[{\"heading\":\"...\",\"text\":\"...\"}],"
            "\"tables\":[{\"name\":\"...\",\"rows\":[[\"列1\",\"列2\"]]}]。"
            "正文必须具体、准确、完整，不虚构引用、测试或来源。"
        )
        for attempt in range(2):
            response = self.model_provider().generate(GenerationRequest(
                prompt=prompt_text + ("\n上次输出不完整，请只返回完整 JSON。" if attempt else ""),
                system_prompt="你是本地技术文档编辑。只输出合法 JSON，不输出 Markdown 或解释。",
                max_tokens=1400, temperature=0.15, seed=42 + attempt,
                metadata={"purpose": "document_content"},
            ))
            try:
                start = response.text.find("{")
                if start < 0:
                    raise ValueError("没有文档 JSON")
                content, _ = json.JSONDecoder().raw_decode(response.text[start:])
                if not isinstance(content, dict):
                    raise ValueError("文档内容不是对象")
                return content
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                error = exc
        raise MediaGenerationError("DOCUMENT_CONTENT_INVALID", f"文档内容生成失败：{error}", "document_content")

    def write(self, content: Any, destination: str | Path, title: str | None = None) -> dict[str, Any]:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        normalized = self._normalize(content, title)
        suffix = path.suffix.casefold()
        if suffix == ".docx":
            self._docx(path, normalized)
        elif suffix == ".pdf":
            self._pdf(path, normalized)
        elif suffix in {".xlsx", ".xlsm"}:
            self._xlsx(path, normalized)
        else:
            raise ValueError("仅支持生成 DOCX、PDF、XLSX、XLSM；旧版 XLS 仅支持读取")
        result = DocumentReader().read(path, max_chars=20_000)
        metadata_path = path.with_suffix(".document.json")
        metadata = {
            "title": normalized["title"], "format": suffix.lstrip("."),
            "path": str(path), "validation": {"opened": True, "text_characters": len(result["text"])},
            "notice": "结构化文档已通过回读；不承诺与人工设计的复杂版式、宏或原始 PDF 排版一致。",
        }
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "path": str(path), "metadata_path": str(metadata_path),
            "title": normalized["title"], "text": result["text"],
            "validation": metadata["validation"],
            "formatted": f"已生成并回读验证 {suffix.upper().lstrip('.')} 文档：{path}",
        }

    @staticmethod
    def _normalize(content: Any, title: str | None) -> dict[str, Any]:
        if isinstance(content, str):
            content = {"paragraphs": [{"text": content}]}
        elif isinstance(content, list):
            content = {"paragraphs": content}
        if not isinstance(content, dict):
            raise ValueError("文档内容必须是字符串、数组或对象")
        paragraphs = content.get("paragraphs", content.get("sections", content.get("content", [])))
        if isinstance(paragraphs, str):
            paragraphs = [{"text": paragraphs}]
        if not isinstance(paragraphs, list):
            raise ValueError("文档 paragraphs 必须是数组")
        normalized_paragraphs = []
        for paragraph in paragraphs:
            if isinstance(paragraph, str):
                normalized_paragraphs.append({"heading": "", "text": paragraph})
            elif isinstance(paragraph, dict):
                text = str(paragraph.get("text", paragraph.get("content", ""))).strip()
                if text:
                    normalized_paragraphs.append({
                        "heading": str(paragraph.get("heading", "")), "text": text,
                    })
        if not normalized_paragraphs and not content.get("tables") and not content.get("sheets") and not content.get("rows"):
            raise ValueError("文档正文和表格不能同时为空")
        tables = content.get("tables", [])
        if content.get("table"):
            tables = [content["table"]]
        if content.get("rows"):
            tables = [{"name": content.get("sheet_name", "Sheet1"), "rows": content["rows"]}]
        return {
            "title": title or str(content.get("title", "EvoMind 文档")),
            "paragraphs": normalized_paragraphs,
            "tables": tables,
            "sheets": content.get("sheets", []),
        }

    @staticmethod
    def _docx(path: Path, content: dict[str, Any]) -> None:
        from docx import Document
        document = Document()
        document.core_properties.author = "EvoMind"
        document.add_heading(content["title"], 0)
        for paragraph in content["paragraphs"]:
            if paragraph["heading"]:
                document.add_heading(paragraph["heading"], level=1)
            document.add_paragraph(paragraph["text"])
        for table in content["tables"]:
            rows = table.get("rows", []) if isinstance(table, dict) else table
            if not rows:
                continue
            grid = document.add_table(rows=1, cols=len(rows[0]))
            grid.style = "Table Grid"
            for row_index, value in enumerate(rows[0]):
                grid.rows[0].cells[row_index].text = str(value)
            for row in rows[1:]:
                cells = grid.add_row().cells
                for index, value in enumerate(row):
                    cells[index].text = str(value)
        document.save(str(path))

    def _pdf(self, path: Path, content: dict[str, Any]) -> None:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        font = self._pdf_font()
        if font is None:
            pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
            font = "STSong-Light"
        else:
            pdfmetrics.registerFont(TTFont("EvoMindCJK", font, subfontIndex=0))
            font = "EvoMindCJK"
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("EvoTitle", parent=styles["Title"], fontName=font, fontSize=18, leading=25, alignment=TA_LEFT)
        heading_style = ParagraphStyle("EvoHeading", parent=styles["Heading1"], fontName=font, fontSize=13, leading=19)
        body_style = ParagraphStyle("EvoBody", parent=styles["BodyText"], fontName=font, fontSize=10, leading=16, wordWrap="CJK")
        story = [Paragraph(escape(content["title"]), title_style), Spacer(1, 6 * mm)]
        for paragraph in content["paragraphs"]:
            if paragraph["heading"]:
                story.append(Paragraph(escape(paragraph["heading"]), heading_style))
            story.append(Paragraph(escape(paragraph["text"]).replace("\n", "<br/>"), body_style))
            story.append(Spacer(1, 3 * mm))
        for table in content["tables"]:
            name, rows = (table.get("name", ""), table.get("rows", [])) if isinstance(table, dict) else ("", table)
            if not rows:
                continue
            if name:
                story.append(Paragraph(escape(str(name)), heading_style))
            cells = [[Paragraph(escape(str(value)), body_style) for value in row] for row in rows]
            grid = Table(cells, repeatRows=1, hAlign="LEFT")
            grid.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), font), ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.extend([grid, Spacer(1, 4 * mm)])
        document = SimpleDocTemplate(str(path), pagesize=A4, title=content["title"], author="EvoMind")
        document.build(story)

    @staticmethod
    def _pdf_font() -> str | None:
        if os.name != "nt":
            return None
        for name in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
            path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name
            if path.is_file():
                return str(path)
        return None

    @staticmethod
    def _xlsx(path: Path, content: dict[str, Any]) -> None:
        from openpyxl import Workbook
        workbook = Workbook()
        sheets = [
            {"name": "文档", "rows": [
                ["标题", content["title"]],
                *[[paragraph["heading"] or "正文", paragraph["text"]] for paragraph in content["paragraphs"]],
            ]},
            *content["sheets"],
            *content["tables"],
        ]
        for index, sheet in enumerate(sheets):
            name = str(sheet.get("name", f"Sheet{index + 1}"))
            name = re.sub(r"[\[\]:*?/\\]", "_", name)[:31] or f"Sheet{index + 1}"
            worksheet = workbook.active if index == 0 else workbook.create_sheet()
            worksheet.title = name
            rows = sheet.get("rows", [])
            for row in rows:
                worksheet.append([DocumentWriter._cell(value) for value in row])
            for column in worksheet.columns:
                letter = column[0].column_letter
                worksheet.column_dimensions[letter].width = min(60, max(12, max(len(str(cell.value or "")) for cell in column) + 2))
        workbook.save(path)

    @staticmethod
    def _cell(value: Any) -> Any:
        if isinstance(value, str):
            if value.startswith(("=", "+", "-", "@")):
                return "'" + value
            return value
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return value
