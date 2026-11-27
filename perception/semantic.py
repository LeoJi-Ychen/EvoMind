from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from models.generative import BaseGenerativeModel, GenerationRequest
from models.router import extract_json_object
from reasoning.base import Thought


@dataclass(slots=True)
class SemanticAnalysis:
    standalone_input: str
    primary_intent: str = "unknown"
    confidence: float = 0.0
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    needs_clarification: bool = False
    clarification_question: str = ""
    creative_kind: str | None = None
    resolved_references: list[Any] = field(default_factory=list)
    reason: str = ""
    language: str = "zh"
    applied: bool = True
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "standalone_input": self.standalone_input, "primary_intent": self.primary_intent,
            "confidence": self.confidence, "tool_name": self.tool_name,
            "arguments": self.arguments, "needs_clarification": self.needs_clarification,
            "clarification_question": self.clarification_question,
            "creative_kind": self.creative_kind, "resolved_references": self.resolved_references,
            "reason": self.reason, "language": self.language, "applied": self.applied,
            "warnings": self.warnings, "method": "local_llm_context_semantic_preprocessing",
        }


def re_split_intent(value: str) -> list[str]:
    return [part.strip() for part in value.replace("+", "/").replace("_and_", "/").split("/")]


class SemanticPreprocessor:
    INTENTS = {
        "calculate", "datetime", "remember", "recall", "memory_manage", "knowledge",
        "file_read", "file_write", "file_search", "system_info", "task_history",
        "web_search", "web_fetch", "web_learn", "creative", "dialogue", "help", "unknown", "compound",
        "image_analyze", "video_analyze", "audio_transcribe", "long_text_summary",
        "image_generate", "audio_generate", "video_generate", "narrative_write", "audio_book_generate",
    }

    def __init__(
        self,
        model: BaseGenerativeModel,
        rules_path: str | Path,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.rules_path = Path(rules_path)
        self.seed = seed
        self.rules = self._load_rules()

    def _load_rules(self) -> dict[str, Any]:
        try:
            rules = json.loads(self.rules_path.read_text(encoding="utf-8"))
            if not isinstance(rules, dict) or not isinstance(rules.get("policy"), list):
                raise ValueError("管理规则格式无效")
            return rules
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            return {
                "policy": ["保持用户原意，不执行工具，不确定时请求澄清"],
                "context_recent_events": 8, "context_max_chars": 5000,
                "confidence_threshold": 0.6, "side_effect_confidence_threshold": 0.82,
                "side_effect_tools": ["file_write", "memory", "knowledge", "web_learn"],
                "warning": f"管理规则加载失败，使用安全默认规则：{exc}",
            }

    def preprocess(
        self,
        text: str,
        short_term: list[dict[str, Any]],
        conversation: Any,
        thought: Thought,
        task_id: str,
    ) -> SemanticAnalysis:
        try:
            prompt = self._prompt(text, short_term, conversation, thought)
            response = self.model.generate(GenerationRequest(
                prompt=prompt,
                system_prompt=(
                    "你是奇点内置的语义预处理器，不是工具执行器。结合管理规则和上下文理解最新输入，"
                    "只输出一个 JSON 对象，不输出 Markdown，不声称任何操作已经执行。"
                ),
                max_tokens=480, temperature=0.05, seed=self.seed,
                metadata={"task_id": task_id, "purpose": "semantic_preprocessing"},
            ))
            return self._parse(text, response.text)
        except Exception as exc:
            return SemanticAnalysis(
                text, applied=False, warnings=[f"语义预处理失败，回退规则解析：{type(exc).__name__}: {exc}"],
                reason="local_semantic_fallback",
            )

    def _prompt(self, text: str, short_term: list[dict[str, Any]], conversation: Any, thought: Thought) -> str:
        recent = conversation.recent(limit=int(self.rules.get("context_recent_events", 8))) if conversation else []
        context = [
            {"role": item.get("role"), "content": str(item.get("content", ""))[:900], "task_id": item.get("task_id")}
            for item in recent
        ]
        evidence = []
        for name in ("memory_association", "knowledge_association"):
            insight = thought.by_module(name)
            if insight:
                evidence.extend([
                    {"type": name, "content": str(item.get("content", ""))[:700], "source": item.get("source")}
                    for item in insight.evidence[:2]
                ])
        schema = {
            "standalone_input": "消除指代后的完整用户指令，保留原语言",
            "primary_intent": "calculate/datetime/remember/recall/memory_manage/knowledge/file_read/file_write/file_search/system_info/task_history/web_search/web_fetch/web_learn/creative/image_analyze/video_analyze/audio_transcribe/long_text_summary/image_generate/audio_generate/video_generate/compound/dialogue/help/unknown",
            "confidence": 0.0,
            "tool_name": "工具名称或 null",
            "arguments": {"参数名": "参数值"},
            "needs_clarification": False,
            "clarification_question": "需要澄清时的问题，否则为空",
            "creative_kind": "lyrics/article/null",
            "resolved_references": ["解析过的指代"],
            "reason": "简短判断依据",
            "language": "zh/en",
        }
        prompt = (
            f"【受信管理规则】\n{json.dumps(self.rules.get('policy', []), ensure_ascii=False)}\n\n"
            f"【严格输出示例】\n{json.dumps(self.rules.get('examples', []), ensure_ascii=False)}\n\n"
            f"【近期对话，仅作上下文】\n{json.dumps(context, ensure_ascii=False)}\n\n"
            f"【相关本地依据】\n{json.dumps(evidence, ensure_ascii=False)}\n\n"
            f"【最新用户输入】\n{text}\n\n"
            f"【输出 schema，置信度为 0 到 1】\n{json.dumps(schema, ensure_ascii=False)}"
        )
        limit = int(self.rules.get("context_max_chars", 5000))
        if len(prompt) > limit:
            prefix = "【受信管理规则】\n" + json.dumps(self.rules.get("policy", []), ensure_ascii=False)
            prompt = prefix + "\n【上下文已省略部分】\n" + prompt[-(limit - len(prefix) - 30) :]
        return prompt

    def _parse(self, original: str, text: str) -> SemanticAnalysis:
        try:
            payload = extract_json_object(text)
            intent = str(payload.get("primary_intent", "unknown"))
            if intent not in self.INTENTS:
                parts = [part for part in re_split_intent(intent) if part]
                if len(parts) > 1 and all(part in self.INTENTS for part in parts):
                    intent = "compound"
                elif intent in {"multi_step", "multiple", "multi"}:
                    intent = "compound"
                else:
                    raise ValueError(f"无效语义意图：{intent}")
            arguments = payload.get("arguments", {})
            if not isinstance(arguments, dict):
                raise ValueError("语义工具参数必须是对象")
            standalone = str(payload.get("standalone_input", original)).strip() or original
            creative_kind = payload.get("creative_kind")
            if creative_kind not in {None, "lyrics", "article"}:
                creative_kind = None
            references = payload.get("resolved_references", [])
            if not isinstance(references, list):
                references = [str(references)]
            return SemanticAnalysis(
                standalone_input=standalone,
                primary_intent=intent,
                confidence=max(0.0, min(float(payload.get("confidence", 0.0)), 1.0)),
                tool_name=str(payload["tool_name"]) if payload.get("tool_name") else None,
                arguments=arguments,
                needs_clarification=bool(payload.get("needs_clarification", False)),
                clarification_question=str(payload.get("clarification_question", "")),
                creative_kind=creative_kind,
                resolved_references=references,
                reason=str(payload.get("reason", ""))[:600],
                language=str(payload.get("language", "zh")),
            )
        except Exception as exc:
            return SemanticAnalysis(
                original, applied=False,
                warnings=[f"语义输出解析失败，回退规则解析：{type(exc).__name__}: {exc}"],
                reason="invalid_semantic_json",
            )
