from __future__ import annotations

import re
from typing import Any

from models.base import ModelResponse
from perception.semantic import SemanticAnalysis


class SemanticPolicy:
    INTENT_TOOLS = {
        "calculate": "calculator", "datetime": "datetime", "remember": "memory",
        "recall": "memory", "memory_manage": "memory", "knowledge": "knowledge",
        "file_read": "file_read", "file_write": "file_write", "file_search": "file_search",
        "system_info": "system_info", "task_history": "task_history",
        "web_search": "web_search", "web_fetch": "web_fetch", "web_learn": "web_learn",
        "image_analyze": "image_analyze", "video_analyze": "video_analyze",
        "audio_transcribe": "audio_transcribe", "long_text_summary": "long_text_summary",
        "image_generate": "image_generate", "audio_generate": "audio_generate", "video_generate": "video_generate",
        "narrative_write": "narrative_write", "audio_book_generate": "audio_book_generate",
    }
    REQUIRED = {
        "calculator": ("expression",), "file_read": ("path",),
        "file_write": ("path", "content"), "file_search": ("pattern",),
        "web_search": ("query",), "web_fetch": ("url",), "web_learn": ("url",),
        "image_analyze": ("path",), "video_analyze": ("path",), "audio_transcribe": ("path",),
        "image_generate": ("prompt",), "audio_generate": ("text",), "video_generate": ("prompt",),
        "narrative_write": ("prompt",), "audio_book_generate": ("prompt",),
    }
    NUMBERS = {
        "零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4",
        "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10",
    }

    def __init__(self, rules: dict) -> None:
        self.rules = rules

    def route(self, analysis: SemanticAnalysis, available_tools: list[str]) -> ModelResponse | None:
        if analysis.needs_clarification:
            return ModelResponse(
                "semantic_dialogue", analysis.confidence,
                {"response": analysis.clarification_question or "请补充缺少的对象或参数。", "supported": True},
                source_text=analysis.standalone_input, reasoning="语义预处理要求澄清",
            )
        if analysis.primary_intent == "creative":
            return ModelResponse(
                "creative", analysis.confidence,
                {"kind": analysis.creative_kind or "article", "instruction": analysis.standalone_input},
                source_text=analysis.standalone_input, reasoning="语义识别创作意图",
            )
        if analysis.primary_intent in {"dialogue", "help"}:
            return ModelResponse(
                analysis.primary_intent, analysis.confidence,
                {"response": "", "supported": True}, source_text=analysis.standalone_input,
                reasoning="语义识别对话或帮助意图",
            )
        tool = analysis.tool_name or self.INTENT_TOOLS.get(analysis.primary_intent)
        if not tool or tool not in available_tools:
            return None
        threshold = float(self.rules.get("confidence_threshold", 0.6))
        if tool in set(self.rules.get("side_effect_tools", [])):
            threshold = float(self.rules.get("side_effect_confidence_threshold", 0.82))
        if analysis.confidence < threshold:
            if tool in set(self.rules.get("side_effect_tools", [])):
                return ModelResponse(
                    "semantic_dialogue", analysis.confidence,
                    {"response": f"我对“{analysis.standalone_input}”的操作意图把握不足。请明确对象、内容和操作，避免误执行。", "supported": True},
                    source_text=analysis.standalone_input, reasoning="副作用工具置信度不足",
                )
            return None
        arguments = self._normalize_arguments(tool, analysis.primary_intent, dict(analysis.arguments))
        if arguments is None:
            return None
        return ModelResponse(
            f"tool:{tool}" if analysis.primary_intent not in self.INTENT_TOOLS else analysis.primary_intent,
            analysis.confidence, arguments,
            source_text=analysis.standalone_input, reasoning="语义预处理后确定性策略路由",
        )

    def _normalize_arguments(
        self, tool: str, intent: str, arguments: dict[str, Any]
    ) -> dict[str, Any] | None:
        aliases = {"expr": "expression", "formula": "expression", "file_path": "path", "url_or_path": "path"}
        for alias, canonical in aliases.items():
            if alias in arguments and canonical not in arguments:
                arguments[canonical] = arguments.pop(alias)
        if tool == "calculator" and "expression" not in arguments and isinstance(arguments.get("operands"), list):
            operations = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "addition": "+", "subtraction": "-", "multiplication": "*", "division": "/"}
            operands = arguments["operands"]
            operation = operations.get(str(arguments.get("operation", "")).casefold())
            if operation and len(operands) == 2 and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in operands):
                arguments["expression"] = f"{operands[0]}{operation}{operands[1]}"
        if tool == "memory" and "action" not in arguments and "operation" in arguments:
            arguments["action"] = {"save": "add", "remember": "add", "store": "add"}.get(
                str(arguments["operation"]).casefold(), str(arguments["operation"])
            )
        if tool == "memory" and intent == "remember":
            arguments.setdefault("action", "add")
            arguments.setdefault("category", "user")
        if tool == "memory" and intent == "recall":
            arguments.setdefault("action", "search")
            arguments.setdefault("query", "")
        if tool == "knowledge":
            arguments.setdefault("action", "search")
        if tool == "memory" and arguments.get("action") == "add" and not str(arguments.get("content", "")).strip():
            return None
        if tool == "memory" and arguments.get("action") not in {"add", "search"} and not arguments.get("action"):
            return None
        if tool == "knowledge" and arguments.get("action") == "search" and not str(arguments.get("query", "")).strip():
            return None
        for key in self.REQUIRED.get(tool, ()):
            if key not in arguments or not isinstance(arguments[key], str) or not arguments[key].strip():
                return None
        if tool == "calculator":
            arguments["expression"] = self._normalize_math(arguments["expression"].strip())
        return arguments

    @classmethod
    def _normalize_math(cls, expression: str) -> str:
        if re.search(r"\d", expression):
            return expression
        match = re.fullmatch(
            r"(零|一|二|两|三|四|五|六|七|八|九|十)(?:和|与|跟)?(零|一|二|两|三|四|五|六|七|八|九|十)(相加|相减|相乘|相除)",
            expression,
        )
        if match:
            operators = {"相加": "+", "相减": "-", "相乘": "*", "相除": "/"}
            return cls.NUMBERS[match.group(1)] + operators[match.group(3)] + cls.NUMBERS[match.group(2)]
        match = re.fullmatch(
            r"(零|一|二|两|三|四|五|六|七|八|九|十)(加|减|乘|除以|除)(零|一|二|两|三|四|五|六|七|八|九|十)",
            expression,
        )
        if match:
            operators = {"加": "+", "减": "-", "乘": "*", "除以": "/", "除": "/"}
            return cls.NUMBERS[match.group(1)] + operators[match.group(2)] + cls.NUMBERS[match.group(3)]
        return expression
