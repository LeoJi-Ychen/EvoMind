from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from models.base import ModelResponse
from perception.semantic import SemanticAnalysis
from multimodal.parameters import parse_duration, parse_positive_int
from multimodal.style import infer_style, normalize_style_name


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
        "code_write": "code_write",
        "document_read": "document_read", "document_write": "document_write",
        "music_analyze": "music_analyze", "music_generate": "music_generate", "song_generate": "song_generate",
        "narrative_write": "narrative_write", "audio_book_generate": "audio_book_generate",
    }
    REQUIRED = {
        "calculator": ("expression",), "file_read": ("path",),
        "file_write": ("path", "content"), "file_search": ("pattern",),
        "web_search": ("query",), "web_fetch": ("url",), "web_learn": ("url",),
        "image_analyze": ("path",), "video_analyze": ("path",), "audio_transcribe": ("path",),
        "image_generate": ("prompt",), "audio_generate": ("text",), "video_generate": ("prompt",),
        "code_write": ("prompt",),
        "document_read": ("path",), "document_write": (),
        "music_analyze": ("path",), "music_generate": ("prompt",), "song_generate": ("prompt",),
        "narrative_write": ("prompt",), "audio_book_generate": ("prompt",),
    }
    NUMBERS = {
        "零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4",
        "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10",
    }

    @staticmethod
    def explicit_media_tool(text: str) -> str | None:
        if not isinstance(text, str) or not text.strip():
            return None
        lowered = text.casefold()
        if re.search(r"(?:不要|别|禁止|无需|不用|不许)\s*(?:生成|制作|创建|合成)|\b(?:do not|don't|never)\s+(?:generate|create|make|produce)", lowered):
            return None
        if re.search(
            r"(?:如何|怎么|什么是|解释|介绍|教程|原理|方法).{0,30}(?:生成|制作|创建|合成)"
            r"|(?:生成|制作|创建|合成)(?:视频|音频|图片|图像)的(?:原理|方法|教程|步骤)"
            r"|\bhow\s+to\b|\bexplain\b|\btutorial\b",
            lowered,
        ):
            return None
        if re.search(r"(?:^|[请帮给 ])(?:画|绘制|draw|paint)\b|(?:画|绘制)一[幅张个只条只]", lowered):
            if not re.search(r"视频|音频|音乐|歌曲|代码|程序|文档|流程图|架构图|怎么|如何|教程|原理|方法|吗|？|\?", lowered):
                return "image_generate"
        if not re.search(
            r"(?:生成|制作|创建|合成|做成|(?<![a-z])(?:generate|create|make|produce|synthesize)\b)"
            r"[^。！？\n]{0,80}(?:视频|短剧|音频|录音|音乐|歌曲|配乐|图片|图像|照片|video|movie|mp4|audio|mp3|music|song|image|picture|photo|png)",
            lowered,
        ):
            return None
        if re.search(r"(?:和|以及|并且|and)\s*(?:(?:一[张段部个])|(?:a|an|one))?\s*(?:图片|图像|照片|image|picture|photo|png)", lowered):
            return None
        if re.search(r"唱一[首段句]|演唱|歌唱|唱\s*[《\"']|sing(?:ing)?\s+(?:a|an|the|this|that|about|of)\b", lowered):
            return "song_generate"
        if any(token in lowered for token in ("视频", "短剧", "video", "movie", "mp4")):
            return "video_generate"
        if any(token in lowered for token in ("朗读", "旁白", "语音", "speech", "narration", "read aloud")):
            return "audio_generate"
        if any(token in lowered for token in ("音乐", "歌曲", "配乐", "旋律", "music", "song", "melody")):
            return "music_generate"
        if any(token in lowered for token in ("音频", "录音", "audio", "mp3")):
            return "audio_generate"
        if any(token in lowered for token in ("图片", "图像", "照片", "image", "picture", "photo", "png")):
            return "image_generate"
        return None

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
            if analysis.creative_kind == "lyrics" and re.search(
                r"唱一[首段句]|演唱|歌唱|唱\s*[《\"']|sing(?:ing)?\s+(?:a|an|the|this|that|about|of)\b",
                analysis.standalone_input.casefold(),
            ):
                return ModelResponse(
                    "tool:song_generate", analysis.confidence, {"prompt": analysis.standalone_input},
                    source_text=analysis.standalone_input, reasoning="识别歌词转歌声与合成伴奏意图",
                )
            if analysis.creative_kind == "code" or re.search(
                r"(?:写|生成|实现|开发|创建).{0,60}(?:代码|程序|脚本|项目|软件|应用)|(?:write|generate|implement|build|create).{0,60}(?:code|program|script|project|application|app)",
                analysis.standalone_input.casefold(),
            ):
                return ModelResponse(
                    "tool:code_write", analysis.confidence, {"prompt": analysis.standalone_input},
                    source_text=analysis.standalone_input, reasoning="识别完整代码项目生成意图",
                )
            if analysis.creative_kind == "narrative" or any(
                token in analysis.standalone_input.casefold()
                for token in ("剧本", "长篇", "小说", "故事", "有声书", "audiobook", "novel")
            ):
                tool = "audio_book_generate" if "有声书" in analysis.standalone_input.casefold() or "audiobook" in analysis.standalone_input.casefold() else "narrative_write"
                return ModelResponse(
                    f"tool:{tool}", analysis.confidence,
                    {"prompt": analysis.standalone_input, "scenes": 4},
                    source_text=analysis.standalone_input, reasoning="结构化长叙事意图",
                )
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
        path = str(analysis.arguments.get("path", analysis.arguments.get("file_path", "")))
        if tool in {"file_read", "file_write"} and Path(path).suffix.casefold() in {".docx", ".pdf", ".xlsx", ".xlsm", ".xls"}:
            tool = "document_read" if tool == "file_read" else "document_write"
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
        arguments = self._normalize_arguments(
            tool, analysis.primary_intent, dict(analysis.arguments), source_text=analysis.standalone_input,
        )
        if arguments is None:
            return None
        intent_name = f"tool:{tool}" if tool in {"document_read", "document_write"} else (
            analysis.primary_intent if analysis.primary_intent in self.INTENT_TOOLS else f"tool:{tool}"
        )
        return ModelResponse(
            intent_name,
            analysis.confidence, arguments,
            source_text=analysis.standalone_input, reasoning="语义预处理后确定性策略路由",
        )

    def _normalize_arguments(
        self, tool: str, intent: str, arguments: dict[str, Any], source_text: str | None = None,
    ) -> dict[str, Any] | None:
        arguments = dict(arguments)
        aliases = {
            "expr": "expression", "formula": "expression", "file_path": "path", "output_path": "path",
            "save_path": "path", "target_path": "path", "destination": "path", "output": "path",
            "file_name": "path", "filename": "path", "url_or_path": "path",
            "art_style": "style", "visual_style": "style", "render_style": "style",
            "palette": "pixel_palette", "block_size": "pixel_block_size",
        }
        for alias, canonical in aliases.items():
            if alias in arguments and canonical not in arguments:
                arguments[canonical] = arguments.pop(alias)
        for key in ("duration", "seconds_per_scene", "scenes", "narration", "style", "pixel_palette", "pixel_block_size"):
            if key in arguments and (arguments[key] is None or (isinstance(arguments[key], str) and not arguments[key].strip())):
                arguments.pop(key)
        if tool == "calculator" and "expression" not in arguments and isinstance(arguments.get("operands"), list):
            operations = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "addition": "+", "subtraction": "-", "multiplication": "*", "division": "/"}
            operands = arguments["operands"]
            operation = operations.get(str(arguments.get("operation", "")).casefold())
            if operation and len(operands) == 2 and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in operands):
                arguments["expression"] = f"{operands[0]}{operation}{operands[1]}"
        if tool in {"video_generate", "image_generate", "music_generate", "song_generate", "narrative_write", "audio_book_generate"}:
            description = next(
                (str(arguments[key]).strip() for key in ("description", "instruction", "content", "topic")
                 if isinstance(arguments.get(key), str) and arguments[key].strip()),
                "",
            )
            current = str(arguments.get("prompt", "")).strip()
            generic = current.casefold().replace(" ", "") in {
                "生成视频", "生成一个视频", "生成一段视频", "给我生成这个视频", "生成图片", "生成一个图片",
                "video_generate", "image_generate", "generate video", "generate image",
            }
            if description and (not current or generic or len(description) > len(current) * 2):
                arguments["prompt"] = description
            elif not current and source_text:
                arguments["prompt"] = source_text
            arguments.pop("description", None)
        if tool == "audio_generate" and "text" not in arguments:
            for key in ("description", "instruction", "content", "prompt"):
                if isinstance(arguments.get(key), str) and arguments[key].strip():
                    arguments["text"] = arguments[key].strip()
                    break
        if tool == "video_generate":
            duration = re.search(r"(\d+(?:\.\d+)?)\s*(?:秒|seconds?\b|s\b)", arguments.get("prompt", ""), re.IGNORECASE)
            if duration and "seconds_per_scene" not in arguments and "duration" not in arguments:
                arguments["duration"] = float(duration.group(1))
            if "duration" in arguments:
                seconds = parse_duration(arguments["duration"], "视频总时长")
                arguments["duration"] = seconds
                if "seconds_per_scene" not in arguments:
                    scene_count = parse_positive_int(arguments.get("scenes", 2), "视频分场数")
                    arguments["seconds_per_scene"] = seconds / max(1, scene_count)
            if "seconds_per_scene" in arguments:
                arguments["seconds_per_scene"] = parse_duration(arguments["seconds_per_scene"], "分场时长", 0.2, 60.0)
            if "scenes" in arguments:
                arguments["scenes"] = parse_positive_int(arguments["scenes"], "视频分场数")
            if "narration" not in arguments:
                narration = re.search(
                    r"(?:旁白|narration)\s*(?:只有|仅|只是|为|是|：|:)?\s*[“\"「『']([^”\"」』']+)",
                    arguments.get("prompt", ""), re.IGNORECASE,
                )
                if narration and narration.group(1).strip():
                    arguments["narration"] = narration.group(1).strip()
        if tool in {"image_generate", "video_generate", "audio_generate", "music_generate", "song_generate", "code_write", "document_write", "narrative_write", "audio_book_generate"}:
            arguments = self._normalize_media_details(tool, arguments, source_text)
        if tool == "song_generate" and "lyrics" not in arguments:
            quoted = re.search(r"[“\"「『'‘]([^”\"」』'’]+)", arguments.get("prompt", ""))
            if quoted and quoted.group(1).strip():
                arguments["lyrics"] = quoted.group(1).strip()
        if tool in {"image_generate", "video_generate"}:
            source = source_text or str(arguments.get("prompt", ""))
            style = normalize_style_name(arguments.get("style")) or infer_style(source)
            if style:
                arguments["style"] = style
            else:
                arguments.pop("style", None)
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

    @staticmethod
    def _normalize_media_details(tool: str, arguments: dict[str, Any], source_text: str | None = None) -> dict[str, Any]:
        arguments = dict(arguments)
        source = str(arguments.get("text" if tool == "audio_generate" and "text" in arguments else "prompt", ""))
        path_source = source_text or source
        if tool in {"image_generate", "video_generate"}:
            resolution = re.search(r"(?<!\d)(\d{2,4})\s*(?:x|×|乘|by|\*)\s*(\d{2,4})(?!\d)", source, re.IGNORECASE)
            if resolution:
                arguments.setdefault("width", int(resolution.group(1)))
                arguments.setdefault("height", int(resolution.group(2)))
            width = re.search(r"(?:宽(?:度)?|width)\s*(?:为|是|:|：)?\s*(\d{2,4})", source, re.IGNORECASE)
            height = re.search(r"(?:高(?:度)?|height)\s*(?:为|是|:|：)?\s*(\d{2,4})", source, re.IGNORECASE)
            if width:
                arguments.setdefault("width", int(width.group(1)))
            if height:
                arguments.setdefault("height", int(height.group(1)))
        output = re.search(
            r"(?:保存为|保存到|输出为|输出文件(?:为|是)?|save(?: as| to)?|output(?: file| path)?)"
            r"\s*[:：]?\s*((?:[A-Za-z]:[\\/][^，。；;\n]+|(?:workspace|data)[/\\][^，。；;\n]+|[\w./\\-]+\.(?:mp3|mp4|png|jpg|jpeg|docx|pdf|xlsx|xls|py|md|json)))\s*$",
            path_source, re.IGNORECASE,
        )
        if output:
            arguments.setdefault("path", output.group(1).strip().strip("\"'“”"))
            source = source[:output.start()].rstrip(" ，,。；;")
            if tool == "audio_generate" and "text" in arguments:
                arguments["text"] = source
            elif "prompt" in arguments:
                arguments["prompt"] = source
        if tool == "music_generate":
            if re.search(r"程序化|算法合成|procedural", source, re.IGNORECASE):
                arguments.setdefault("backend", "procedural")
            elif re.search(r"神经网络|大模型|neural", source, re.IGNORECASE):
                arguments.setdefault("backend", "neural")
            duration = re.search(r"(\d+(?:\.\d+)?)\s*(?:秒|seconds?\b|s\b)", source, re.IGNORECASE)
            if duration:
                arguments.setdefault("duration", float(duration.group(1)))
        if tool == "document_write":
            suffix = Path(str(arguments.get("path", ""))).suffix.casefold().lstrip(".")
            if suffix in {"docx", "pdf", "xlsx", "xlsm"}:
                arguments.setdefault("format", suffix)
        if tool == "audio_generate" and isinstance(arguments.get("text"), str):
            content = re.search(r"(?:内容|文本|正文)\s*(?:为|是|：|:)\s*(.+)$", arguments["text"], re.DOTALL)
            if content and any(token in arguments["text"][:content.start()].casefold() for token in ("音频", "语音", "朗读", "audio", "speech")):
                arguments["text"] = content.group(1).strip()
            else:
                arguments["text"] = SemanticPolicy._spoken_text(arguments["text"])
        return arguments

    @staticmethod
    def _spoken_text(text: str) -> str:
        text = text.strip()
        converted = re.fullmatch(r"(?:把|将)(.+?)(?:转换|转化|转)成(?:语音|音频)", text, re.DOTALL)
        if converted:
            return converted.group(1).strip(" \t\r\n，,：:")
        quoted = re.search(r"(?:朗读|念|说|say|speak|read(?:\s+aloud)?)\s*[“\"「『']([^”\"」』']+)", text, re.IGNORECASE)
        if quoted:
            return quoted.group(1).strip()
        text = re.sub(
            r"^(?:请|帮我|给我)?\s*(?:生成|制作|创建|合成|做成)?\s*(?:一[段个首])?\s*"
            r"(?:纯)?(?:音频|语音|录音|audio|speech|text\s+to\s+speech)\s*(?:，|,|：|:)?\s*",
            "", text, flags=re.IGNORECASE,
        )
        text = re.sub(r"^(?:朗读|念|读|说|say|speak|read(?:\s+aloud)?)(?:一下)?\s*(?:，|,|：|:)?\s*", "", text, flags=re.IGNORECASE)
        return text.strip(" \t\r\n，,：:")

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
