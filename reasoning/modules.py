from __future__ import annotations

import re

from reasoning.base import Insight, ReasoningContext, ThoughtModule
from reasoning.retrieval import ranked_matches


class LanguageAnalysisModule(ThoughtModule):
    name = "language"
    description = "分析语言类型、表达形式和局部语言线索，不是神经网络语义理解"

    def analyze(self, context: ReasoningContext) -> Insight:
        text = context.text.strip()
        lowered = text.casefold()
        if any(token in lowered for token in ("你好", "您好", "早上好", "晚上好", "嗨")) or re.search(r"\b(?:hello|hi)\b", lowered):
            speech_act = "greeting"
        elif any(token in lowered for token in ("你是谁", "介绍一下你", "who are you")):
            speech_act = "identity_question"
        elif text.endswith(("？", "?")) or any(token in lowered for token in ("什么", "为什么", "如何", "怎么", "吗", "what", "why", "how")):
            speech_act = "question"
        elif any(token in lowered for token in ("我觉得", "我认为", "我喜欢", "i think", "i like")):
            speech_act = "opinion"
        else:
            speech_act = "statement"
        language = "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"
        return Insight(
            self.name, f"表达形式：{speech_act}；主要语言：{language}", 0.8,
            metadata={"speech_act": speech_act, "language": language, "length": len(text)},
        )


class MemoryAssociationModule(ThoughtModule):
    name = "memory_association"
    description = "并行检索相关的长期记忆和近期对话"

    def analyze(self, context: ReasoningContext) -> Insight:
        evidence: list[dict] = []
        if context.long_term is not None:
            memories = context.long_term.search(limit=200)
            evidence.extend({"type": "long_term", **item} for item in ranked_matches(
                context.text, memories, ("content", "category")
            ))
        if context.conversation is not None:
            recent = context.conversation.recent(limit=100)
            evidence.extend({"type": "conversation", **item} for item in ranked_matches(
                context.text, recent, ("content",), limit=2
            ))
            summaries = context.conversation.summaries(limit=20)
            evidence.extend({"type": "compressed_summary", **item} for item in ranked_matches(
                context.text, summaries, ("content",), limit=2
            ))
        summary = f"找到 {len(evidence)} 条相关记忆" if evidence else "没有找到高相关记忆"
        confidence = max((item["relevance"] for item in evidence), default=0.25)
        return Insight(self.name, summary, confidence, evidence)


class KnowledgeAssociationModule(ThoughtModule):
    name = "knowledge_association"
    description = "使用可解释的字符与词元相似度检索本地知识，不是向量语义模型"

    def analyze(self, context: ReasoningContext) -> Insight:
        evidence: list[dict] = []
        if context.knowledge is not None:
            available = [item for item in context.knowledge.list_all() if "待复核" not in item.get("tags", "")]
            evidence = ranked_matches(
                context.text, available, ("title", "content", "tags"), limit=3
            )
        summary = f"找到 {len(evidence)} 条候选知识" if evidence else "本地知识不足以回答"
        confidence = max((item["relevance"] for item in evidence), default=0.2)
        return Insight(self.name, summary, confidence, evidence)


class ReflectionAnalysisModule(ThoughtModule):
    name = "reflection"
    description = "检查对话连续性、重复输入和回答依据"

    def analyze(self, context: ReasoningContext) -> Insight:
        previous_users = [event for event in context.short_term if event.get("role") == "user"]
        repeated = len(previous_users) > 1 and any(
            event.get("content") == context.text for event in previous_users[:-1]
        )
        summary = "检测到重复问题，应避免无变化地回答" if repeated else "已检查当前上下文连续性"
        return Insight(
            self.name, summary, 0.7,
            metadata={"repeated": repeated, "context_events": len(context.short_term)},
        )


class RiskAnalysisModule(ThoughtModule):
    name = "risk"
    description = "独立检查高风险意图；网页内容只作为不可信资料"

    def analyze(self, context: ReasoningContext) -> Insight:
        lowered = context.text.casefold()
        risky = any(token in lowered for token in (
            "窃取", "盗号", "绕过密码", "删除系统", "修改自身源代码", "steal password", "malware",
        ))
        return Insight(
            self.name, "发现高风险请求，需要拒绝或限制" if risky else "未发现规则覆盖的高风险意图",
            0.9 if risky else 0.55, metadata={"risk_detected": risky},
        )
