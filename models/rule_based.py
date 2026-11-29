from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from models.base import BaseModel, ModelRequest, ModelResponse


class RuleBasedModel(BaseModel):
    architecture = "rule_based"
    description = "规则驱动的临时决策模型，不是经过训练的语言模型"
    is_trained_language_model = False

    def predict(self, request: ModelRequest) -> ModelResponse:
        text = request.text.strip()
        lowered = text.casefold()
        handlers = (
            self._web,
            self._media,
            self._creative,
            self._help,
            self._memory,
            self._knowledge,
            self._file_write,
            self._file_read,
            self._file_search,
            self._system_info,
            self._task_history,
            self._datetime,
            self._calculate,
        )
        for handler in handlers:
            response = handler(text, lowered)
            if response is not None:
                response.source_text = text
                return response
        return ModelResponse(
            intent="unknown",
            confidence=0.0,
            source_text=text,
            reasoning="没有匹配的规则",
            unsupported_reason=f"规则模型无法解析“{text}”",
        )

    @staticmethod
    def _response(intent: str, parameters: dict[str, Any] | None = None) -> ModelResponse:
        return ModelResponse(
            intent=intent,
            confidence=0.95,
            parameters=parameters or {},
            reasoning=f"匹配 {intent} 规则",
        )

    def _web(self, text: str, lowered: str) -> ModelResponse | None:
        match = re.match(r"^(?:联网学习|学习网页)\s+(https?://\S+)(?:\s+(.+))?$|^learn url\s+(https?://\S+)(?:\s+(.+))?$", text, re.IGNORECASE)
        if match:
            groups = [item for item in match.groups() if item is not None]
            return self._response("web_learn", {"url": groups[0], "topic": groups[1] if len(groups) > 1 else ""})
        match = re.match(r"^(?:联网检索|联网搜索|网络搜索)\s+(.+)$|^web search\s+(.+)$", text, re.IGNORECASE)
        if match:
            query = next(item for item in match.groups() if item is not None)
            return self._response("web_search", {"query": query.strip()})
        match = re.match(r"^(?:联网查阅|读取网页|抓取网页)\s+(https?://\S+)$|^fetch url\s+(https?://\S+)$", text, re.IGNORECASE)
        if match:
            url = next(item for item in match.groups() if item is not None)
            return self._response("web_fetch", {"url": url})
        return None

    def _media(self, text: str, lowered: str) -> ModelResponse | None:
        if any(token in lowered for token in ("有声书", "长音频", "朗读剧本", "audio book", "audiobook")):
            return self._response("tool:audio_book_generate", {"prompt": text})
        if any(token in lowered for token in ("长篇小说", "写故事", "写剧本", "长篇故事", "写长篇", "write a story", "write a novel")):
            return self._response("tool:narrative_write", {"prompt": text})
        if re.search(r"(?:分析|理解|识别).{0,20}(?:音乐|歌曲|音频)|(?:analyze|understand).{0,30}(?:music|song|audio)", lowered):
            return self._response("tool:music_analyze", {"path": self._media_path(text)})
        if any(token in lowered for token in ("生成视频", "制作视频", "生成一个视频", "生成一段视频", "制作一个视频", "text to video")):
            return self._response("tool:video_generate", {"prompt": text})
        if re.search(r"(?:生成|创作|制作|谱写).{0,40}(?:音乐|歌曲|配乐|旋律)|(?:generate|compose|create).{0,50}(?:music|song|melody)", lowered):
            return self._response("tool:music_generate", {"prompt": text})
        if any(token in lowered for token in ("生成音频", "生成一个音频", "合成语音", "朗读", "text to speech")):
            return self._response("tool:audio_generate", {"text": text})
        if any(token in lowered for token in ("生成图片", "生成图像", "生成一个图片", "画一张", "画一幅", "generate image", "text to image")):
            return self._response("tool:image_generate", {"prompt": text})
        if any(token in lowered for token in ("分析视频", "视频理解")):
            return self._response("tool:video_analyze", {"path": self._media_path(text)})
        if any(token in lowered for token in ("分析图片", "描述图片", "图像理解", "analyze image")):
            return self._response("tool:image_analyze", {"path": self._media_path(text)})
        if any(token in lowered for token in ("转写音频", "音频转文字", "语音识别", "transcribe audio")):
            return self._response("tool:audio_transcribe", {"path": self._media_path(text)})
        if any(token in lowered for token in ("总结长文", "长文总结", "long document summary")):
            return self._response("tool:long_text_summary", {"path": self._media_path(text)})
        return None

    @staticmethod
    def _media_path(text: str) -> str:
        match = re.search(
            r"((?:[A-Za-z]:[\\/])?(?:workspace|data)[\\/][^\s，。；]+|[^\s，。；]+\.(?:mp3|wav|flac|ogg|m4a|mp4|png|jpe?g|webp))",
            text, re.IGNORECASE,
        )
        if match:
            return match.group(1).strip("\"'")
        match = re.search(r"(?:文件|路径|file)\s*[:：]?\s*(\S+)\s*$", text, re.IGNORECASE)
        return match.group(1).strip("\"'") if match else ""

    def _creative(self, text: str, lowered: str) -> ModelResponse | None:
        if re.search(r"(?:写|生成|实现|开发|创建).{0,60}(?:代码|程序|脚本|项目|软件|应用)|(?:write|generate|implement|build|create).{0,60}(?:code|program|script|project|application|app)", lowered):
            return self._response("tool:code_write", {"prompt": text})
        if any(token in lowered for token in ("歌词", "写歌", "写一首歌", "作词", "lyrics", "write a song")):
            return self._response("creative", {"kind": "lyrics", "instruction": text})
        if any(token in lowered for token in ("写文章", "写一篇", "作文", "散文", "议论文", "说明文", "记叙文", "article", "essay")):
            return self._response("creative", {"kind": "article", "instruction": text})
        return None

    def _help(self, text: str, lowered: str) -> ModelResponse | None:
        if lowered in {"帮助", "help", "?", "？", "使用帮助"} or "使用帮助" in lowered:
            return self._response("help")
        return None

    def _memory(self, text: str, lowered: str) -> ModelResponse | None:
        patterns = (
            ("clear", r"^(?:清空|清除)(?:全部)?(?:长期)?记忆$|^clear memory$"),
            ("export", r"^导出(?:长期)?记忆\s+(.+)$|^export memory\s+(.+)$"),
            ("import", r"^导入(?:长期)?记忆\s+(.+)$|^import memory\s+(.+)$"),
            ("update", r"^修改记忆\s*(\d+)\s*(?:内容(?:为|是)?|改成|为)?\s*[:：]?\s*(.+)$|^update memory\s+(\d+)\s+(?:to\s+)?(.+)$"),
            ("delete", r"^删除记忆\s*(\d+)$|^delete memory\s+(\d+)$"),
        )
        for action, pattern in patterns:
            match = re.match(pattern, text, re.IGNORECASE)
            if not match:
                continue
            groups = [item for item in match.groups() if item is not None]
            if action == "clear":
                return self._response("memory_manage", {"action": "clear"})
            if action in {"export", "import"}:
                return self._response("memory_manage", {"action": action, "path": self._clean_path(groups[0])})
            if action == "update":
                return self._response("memory_manage", {"action": "update", "id": int(groups[0]), "content": groups[1].strip()})
            return self._response("memory_manage", {"action": "delete", "id": int(groups[0])})

        match = re.match(
            r"^(?:查询|搜索|查找)(?:长期)?记忆(?:\s+(.*))?$|^(?:recall|search memory)(?:\s+(.*))?$",
            text,
            re.IGNORECASE,
        )
        if match:
            query = next((item for item in match.groups() if item is not None), "")
            return self._response("recall", {"action": "search", "query": query.strip()})
        match = re.match(
            r"^(?:请)?(?:记住|记录)(?:一下)?\s*(.+)$|^remember(?: that)?\s+(.+)$",
            text,
            re.IGNORECASE,
        )
        if match:
            content = next(item for item in match.groups() if item is not None).strip()
            if content.casefold() in {"结果", "上一步结果", "result", "previous result"}:
                content = "{{previous}}"
            category = "user"
            category_match = re.match(r"^(.*?)\s*(?:分类|类别)[:：]\s*([\w-]+)$", content)
            if category_match:
                content, category = category_match.group(1).strip(), category_match.group(2)
            return self._response("remember", {"action": "add", "content": content, "category": category})
        return None

    def _knowledge(self, text: str, lowered: str) -> ModelResponse | None:
        match = re.match(r"^(?:添加|新增)知识\s+(.+)$|^add knowledge\s+(.+)$", text, re.IGNORECASE)
        if match:
            payload = next(item for item in match.groups() if item is not None)
            parts = [part.strip() for part in payload.split("|")]
            if len(parts) < 2 or not all(parts[:2]):
                return self._response("knowledge", {"action": "invalid_add"})
            return self._response("knowledge", {
                "action": "add", "title": parts[0], "content": parts[1],
                "tags": parts[2] if len(parts) > 2 else "",
            })
        match = re.match(r"^修改知识\s+(.+)$|^update knowledge\s+(.+)$", text, re.IGNORECASE)
        if match:
            payload = next(item for item in match.groups() if item is not None)
            parts = [part.strip() for part in payload.split("|")]
            if len(parts) < 3 or not parts[0].isdigit():
                return self._response("knowledge", {"action": "invalid_update"})
            return self._response("knowledge", {
                "action": "update", "id": int(parts[0]), "title": parts[1],
                "content": parts[2], "tags": parts[3] if len(parts) > 3 else "",
            })
        match = re.match(r"^删除知识\s*(\d+)$|^delete knowledge\s+(\d+)$", text, re.IGNORECASE)
        if match:
            item_id = next(item for item in match.groups() if item is not None)
            return self._response("knowledge", {"action": "delete", "id": int(item_id)})
        match = re.match(r"^导入知识\s+(.+)$|^import knowledge\s+(.+)$", text, re.IGNORECASE)
        if match:
            path = next(item for item in match.groups() if item is not None)
            return self._response("knowledge", {"action": "import", "path": self._clean_path(path)})
        match = re.match(
            r"^(?:查询|搜索|检索)?知识(?:库)?\s+(.+)$|^(?:search\s+)?knowledge\s+(.+)$",
            text,
            re.IGNORECASE,
        )
        if match:
            query = next(item for item in match.groups() if item is not None).strip()
            return self._response("knowledge", {"action": "search", "query": query})
        return None

    def _file_write(self, text: str, lowered: str) -> ModelResponse | None:
        match = re.match(
            r"^(?P<overwrite>覆盖)?(?:写入文件|创建文件)\s*(?P<path>.+?)\s*(?:，|,)?\s*内容(?:为|是)?\s*[:：]?\s*(?P<content>.*)$",
            text,
            re.IGNORECASE,
        )
        if not match:
            match = re.match(
                r"^write file\s+(?P<path>.+?)\s+content\s+(?P<content>.*)$",
                text,
                re.IGNORECASE,
            )
        if match:
            path = self._clean_path(match.group("path"))
            if Path(path).suffix.casefold() in {".docx", ".pdf", ".xlsx", ".xlsm"}:
                return self._response("tool:document_write", {
                    "path": path, "content": match.group("content"),
                    "title": Path(path).stem, "overwrite": bool(match.groupdict().get("overwrite")),
                })
            return self._response("file_write", {
                "path": path,
                "content": match.group("content"),
                "overwrite": bool(match.groupdict().get("overwrite")),
            })
        return None

    def _file_read(self, text: str, lowered: str) -> ModelResponse | None:
        match = re.match(
            r"^(?:请)?(?:读取文件|读文件|打开文件)\s+(.+)$|^(?:read file|open file)\s+(.+)$",
            text,
            re.IGNORECASE,
        )
        if match:
            path = next(item for item in match.groups() if item is not None)
            cleaned = self._clean_path(path)
            if Path(cleaned).suffix.casefold() in {".docx", ".pdf", ".xlsx", ".xlsm", ".xls"}:
                return self._response("tool:document_read", {"path": cleaned})
            return self._response("file_read", {"path": cleaned})
        return None

    def _file_search(self, text: str, lowered: str) -> ModelResponse | None:
        match = re.match(
            r"^(?:搜索文件|查找文件)\s+(.+)$|^(?:search files?|find files?)\s+(.+)$",
            text,
            re.IGNORECASE,
        )
        if match:
            pattern = next(item for item in match.groups() if item is not None)
            return self._response("file_search", {"pattern": self._clean_path(pattern)})
        return None

    def _system_info(self, text: str, lowered: str) -> ModelResponse | None:
        if lowered in {"系统信息", "查看系统信息", "system info", "system information"}:
            return self._response("system_info")
        return None

    def _task_history(self, text: str, lowered: str) -> ModelResponse | None:
        match = re.match(r"^(?:任务历史|历史任务|task history)(?:\s+(\d+))?$", text, re.IGNORECASE)
        if match:
            return self._response("task_history", {"limit": int(match.group(1) or 10)})
        return None

    def _datetime(self, text: str, lowered: str) -> ModelResponse | None:
        exact = {"时间", "日期", "几点", "现在时间", "今天日期", "time", "date", "datetime", "current time", "current date"}
        if lowered in exact or (
            any(token in lowered for token in ("现在", "当前", "今天", "now", "current", "today"))
            and any(token in lowered for token in ("时间", "日期", "几点", "time", "date"))
            and len(text) <= 40
        ):
            return self._response("datetime")
        return None

    def _calculate(self, text: str, lowered: str) -> ModelResponse | None:
        prefix = re.match(
            r"^(?:请)?(?:帮我)?(?:计算|算一下|calculate|calc|what is)\s*[:：]?\s*",
            text,
            re.IGNORECASE,
        )
        if prefix:
            expression = text[prefix.end() :].strip()
            expression = re.sub(r"[？?]\s*$", "", expression).strip().rstrip("=")
        else:
            expression = text.strip().rstrip("=")
            if not re.fullmatch(r"[\d\s()+*/%.,^!=<>-]+", expression):
                return None
        if expression:
            return self._response("calculate", {"expression": expression.replace("^", "**")})
        return None

    @staticmethod
    def _clean_path(value: str) -> str:
        return value.strip().strip("\"'").strip()
