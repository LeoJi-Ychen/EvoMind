from __future__ import annotations

from pathlib import Path
from typing import Any

from multimodal.encoder import MediaEncoder
from multimodal.hub import SpecialistModelHub
from multimodal.vision import QwenVisionAnalyzer


class DocumentReader:
    def __init__(self, hub: SpecialistModelHub | None = None, vision_model_path: str | Path | None = None) -> None:
        self.hub = hub
        self.vision_model_path = Path(vision_model_path) if vision_model_path else None

    def read(
        self, path: str | Path, ocr: bool = False, max_pages: int = 8,
        max_rows: int = 200, max_chars: int = 200_000,
    ) -> dict[str, Any]:
        path = Path(path)
        suffix = path.suffix.casefold()
        if suffix == ".docx":
            result = self._docx(path)
        elif suffix == ".pdf":
            result = self._pdf(path, ocr, max(1, min(max_pages, 100)))
        elif suffix in {".xlsx", ".xlsm"}:
            result = self._xlsx(path, max(1, min(max_rows, 5000)))
        elif suffix == ".xls":
            result = self._xls(path, max(1, min(max_rows, 5000)))
        else:
            raise ValueError("仅支持 DOCX、PDF、XLSX、XLSM、XLS 文档；DOC 需要另行转换")
        text = result.pop("text")
        result.update({
            "path": str(path), "text": text[:max_chars], "truncated": len(text) > max_chars,
            "formatted": text[:max_chars] if text.strip() else "未提取到文本；请检查是否为扫描件或空文档",
        })
        return result

    @staticmethod
    def _docx(path: Path) -> dict[str, Any]:
        from docx import Document
        document = Document(str(path))
        blocks = []
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                blocks.append({
                    "type": "paragraph", "style": paragraph.style.name,
                    "text": paragraph.text,
                })
        for table_index, table in enumerate(document.tables, 1):
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            blocks.append({"type": "table", "index": table_index, "rows": rows})
        text = "\n".join(
            block["text"] if block["type"] == "paragraph"
            else "\n".join("\t".join(row) for row in block["rows"])
            for block in blocks
        )
        return {"format": "docx", "blocks": blocks, "text": text, "extraction": "python-docx"}

    def _pdf(self, path: Path, ocr: bool, max_pages: int) -> dict[str, Any]:
        from pypdf import PdfReader
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted:
            raise ValueError("加密 PDF 暂不支持；请先提供已授权的解密版本")
        pages = []
        warnings = []
        for index, page in enumerate(reader.pages[:max_pages], 1):
            text = page.extract_text() or ""
            pages.append({"page": index, "text": text, "method": "text"})
        if ocr and any(not page["text"].strip() for page in pages):
            if self.hub is None or self.vision_model_path is None:
                raise ValueError("扫描 PDF 的本地 OCR 需要配置视觉模型")
            self._ocr_pages(path, pages)
        if len(reader.pages) > max_pages:
            warnings.append(f"仅读取前 {max_pages} 页，共 {len(reader.pages)} 页")
        if any(page["method"] == "ocr" for page in pages):
            warnings.append("OCR 结果来自本地视觉模型，仍需人工核对原图")
        text = "\n\n".join(f"## 第 {page['page']} 页\n{page['text']}" for page in pages)
        return {
            "format": "pdf", "pages": pages, "page_count": len(reader.pages),
            "text": text, "extraction": "pypdf+local_vision_ocr" if ocr else "pypdf",
            "warnings": warnings,
        }

    def _ocr_pages(self, path: Path, pages: list[dict[str, Any]]) -> None:
        import pypdfium2
        document = pypdfium2.PdfDocument(str(path))
        try:
            def operate(model):
                for page in pages:
                    if page["text"].strip():
                        continue
                    with MediaEncoder.temporary_directory() as temporary:
                        pdf_page = document.get_page(page["page"] - 1)
                        image = pdf_page.render(scale=1.5).to_pil()
                        image_path = Path(temporary) / f"page_{page['page']}.png"
                        image.save(image_path)
                        page["text"] = model.analyze_image(
                            image_path, "请逐字提取此 PDF 页面中的文字，保留语言、标题和表格，不要解释或补写。"
                        )
                        page["method"] = "ocr"
            self.hub.run(
                "vision", lambda: QwenVisionAnalyzer(self.vision_model_path).load(), operate,
            )
        finally:
            document.close()

    @staticmethod
    def _xlsx(path: Path, max_rows: int) -> dict[str, Any]:
        from openpyxl import load_workbook
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheets = []
            for worksheet in workbook.worksheets:
                rows = [list(row) for row in worksheet.iter_rows(
                    min_row=1, max_row=min(worksheet.max_row, max_rows), values_only=True,
                )]
                sheets.append({
                    "name": worksheet.title, "rows": rows,
                    "truncated": worksheet.max_row > max_rows,
                })
            text = "\n\n".join(
                f"## {sheet['name']}\n" + "\n".join("\t".join("" if value is None else str(value) for value in row) for row in sheet["rows"])
                for sheet in sheets
            )
            return {
                "format": "xlsx", "sheets": sheets, "text": text,
                "extraction": "openpyxl_read_only_cached_values",
                "warnings": ["公式读取的是文件中缓存的结果，不重新计算公式"],
            }
        finally:
            workbook.close()

    @staticmethod
    def _xls(path: Path, max_rows: int) -> dict[str, Any]:
        import xlrd
        workbook = xlrd.open_workbook(str(path))
        sheets = []
        for worksheet in workbook.sheets():
            rows = []
            for row_index in range(min(worksheet.nrows, max_rows)):
                rows.append([worksheet.cell_value(row_index, column) for column in range(worksheet.ncols)])
            sheets.append({"name": worksheet.name, "rows": rows, "truncated": worksheet.nrows > max_rows})
        workbook.release_resources()
        text = "\n\n".join(
            f"## {sheet['name']}\n" + "\n".join("\t".join(str(value) for value in row) for row in sheet["rows"])
            for sheet in sheets
        )
        return {"format": "xls", "sheets": sheets, "text": text, "extraction": "xlrd"}
