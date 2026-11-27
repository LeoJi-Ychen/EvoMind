from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class InputSegment:
    text: str
    index: int
    keywords: list[str] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)
    intent_hint: str = "unknown"


@dataclass(slots=True)
class PerceptionResult:
    raw_text: str
    cleaned_text: str
    segments: list[InputSegment]
    warnings: list[str] = field(default_factory=list)


class Perception:
    KEYWORDS = {
        "calculate": ("计算", "算一下", "calculate", "calc", "math"),
        "datetime": ("时间", "日期", "几点", "time", "date", "datetime"),
        "remember": ("记住", "记忆", "remember", "memorize"),
        "recall": ("查询记忆", "回忆", "记起", "recall", "search memory"),
        "knowledge": ("知识", "knowledge"),
        "file_read": ("读取文件", "读文件", "read file", "open file"),
        "file_write": ("写入文件", "创建文件", "write file", "create file"),
        "file_search": ("搜索文件", "查找文件", "search file", "find file"),
        "system_info": ("系统信息", "system info", "system information"),
        "task_history": ("任务历史", "历史任务", "task history"),
        "help": ("帮助", "help"),
    }
    SPLIT_PATTERN = re.compile(
        r"\s*(?:；|;|\n+|，\s*(?:然后|接着|随后)\s*|,\s*then\s+|\s+(?:然后|接着|随后)\s+|\s+and\s+then\s+|\s+then\s+)\s*",
        re.IGNORECASE,
    )

    def __init__(self, max_input_length: int = 10_000) -> None:
        self.max_input_length = max_input_length

    def parse(self, text: str) -> PerceptionResult:
        if not isinstance(text, str):
            raise TypeError("用户输入必须是字符串")
        cleaned = text.replace("\x00", "").strip()
        warnings: list[str] = []
        if len(cleaned) > self.max_input_length:
            cleaned = cleaned[: self.max_input_length]
            warnings.append(f"输入过长，已截取前 {self.max_input_length} 个字符")
        if not cleaned:
            return PerceptionResult(text, cleaned, [], ["输入为空"])
        pieces = [piece.strip(" ，,") for piece in self.SPLIT_PATTERN.split(cleaned)]
        segments = [self._parse_segment(piece, index) for index, piece in enumerate(pieces, 1) if piece]
        return PerceptionResult(text, cleaned, segments, warnings)

    def _parse_segment(self, text: str, index: int) -> InputSegment:
        lowered = text.casefold()
        keywords = [token for token in re.findall(r"[a-zA-Z_]+|[\u4e00-\u9fff]+", lowered)]
        parameters: dict[str, Any] = {
            "quoted_strings": re.findall(r"[\"']([^\"']+)[\"']", text),
            "numbers": re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", text),
        }
        hint = "unknown"
        priorities = (
            "recall", "file_read", "file_write", "file_search", "task_history",
            "system_info", "knowledge", "remember", "datetime", "calculate", "help",
        )
        for intent in priorities:
            if any(keyword in lowered for keyword in self.KEYWORDS[intent]):
                hint = intent
                break
        if hint == "unknown" and re.search(r"\d\s*[-+*/%^]", text):
            hint = "calculate"
        return InputSegment(text, index, keywords, parameters, hint)
