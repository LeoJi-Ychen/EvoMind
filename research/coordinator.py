from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.types import TaskStatus, ToolResult
from learning.continual import ContinualLearner
from models.generative import BaseGenerativeModel, GenerationRequest
from models.router import extract_json_object
from perception.semantic import SemanticAnalysis
from reasoning.base import Thought
from tools.base import ToolContext
from tools.web_tools import WebFetchTool, WebSearchTool


@dataclass(slots=True)
class ResearchResult:
    needed: bool
    query: str = ""
    reason: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    attempts: list[tuple[str, dict[str, Any], ToolResult]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "needed": self.needed, "query": self.query, "reason": self.reason,
            "sources": self.sources, "candidate_ids": [item.get("id") for item in self.candidates],
            "attempts": [{"tool": name, "arguments": arguments, "result": result.to_dict()} for name, arguments, result in self.attempts],
            "warnings": self.warnings, "learning_status": "候选知识，未自动晋级为事实",
        }


class AutoResearchCoordinator:
    def __init__(
        self,
        model: BaseGenerativeModel,
        search: WebSearchTool,
        fetch: WebFetchTool,
        learner: ContinualLearner,
        enabled: bool = True,
        auto_learn: bool = True,
        max_results: int = 3,
        fetch_pages: int = 1,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.search = search
        self.fetch = fetch
        self.learner = learner
        self.enabled = enabled
        self.auto_learn = auto_learn
        self.max_results = max_results
        self.fetch_pages = fetch_pages
        self.seed = seed

    def research(
        self, user_input: str, analysis: SemanticAnalysis, thought: Thought, task_id: str
    ) -> ResearchResult:
        if not self._eligible(user_input, analysis, thought):
            return ResearchResult(False, reason="已有本地依据或输入不属于资料问题")
        decision = self._decide(user_input, task_id)
        if not decision["needed"] and self._requires_external_sources(user_input):
            decision = {
                "needed": True, "query": user_input.strip(),
                "reason": "本地资料不足，问题具有明确外部资料检索特征",
            }
        if not decision["needed"]:
            return ResearchResult(False, reason=decision["reason"])
        result = ResearchResult(True, decision["query"], decision["reason"])
        context = ToolContext(metadata={"auto_research_allowed": True, "task_id": task_id})
        searched = self.search.run({"query": result.query, "limit": self.max_results}, context)
        result.attempts.append(("web_search", {"query": result.query}, searched))
        if not searched.success:
            result.warnings.append(f"自动检索失败：{searched.error}")
            return result
        preferred = [{"url": url, "title": "官方文档"} for url in self._official_urls(user_input)]
        items = [*preferred, *searched.data.get("items", [])][: self.fetch_pages]
        for item in items:
            url = item.get("url")
            if not url:
                continue
            fetched = self.fetch.run({"url": url}, context)
            result.attempts.append(("web_fetch", {"url": url}, fetched))
            if not fetched.success:
                result.warnings.append(f"网页读取失败：{fetched.error}")
                continue
            source = {
                "title": fetched.data.get("title"), "url": fetched.data.get("url"),
                "content": fetched.data.get("content", "")[:3500],
                "authority": fetched.data.get("authority"), "type": "auto_research",
            }
            result.sources.append(source)
            if self.auto_learn:
                learned = self.learner.propose(
                    f"资料《{source['title'] or source['url']}》摘录：{source['content'][:1600]}",
                    source_type="web", source_ref=source["url"], url=source["url"],
                )
                result.candidates.append(learned["candidate"])
        if not result.sources:
            result.warnings.append("未获得可用网页证据，将使用本地知识与模型")
        return result

    def _eligible(self, user_input: str, analysis: SemanticAnalysis, thought: Thought) -> bool:
        if not self.enabled or not analysis.applied or analysis.needs_clarification:
            return False
        if analysis.primary_intent not in {"dialogue", "unknown", "knowledge"}:
            return False
        knowledge = thought.by_module("knowledge_association")
        memory = thought.by_module("memory_association")
        has_knowledge = bool(knowledge and knowledge.evidence and knowledge.evidence[0].get("relevance", 0) >= 0.3)
        has_memory = bool(memory and any(
            item.get("type") == "long_term" and item.get("relevance", 0) >= 0.35
            for item in memory.evidence
        ))
        return not has_knowledge and not has_memory

    @staticmethod
    def _official_urls(user_input: str) -> list[str]:
        import re
        match = re.search(r"Python\s*(\d+\.\d+)", user_input, re.IGNORECASE)
        if match:
            return [f"https://docs.python.org/{match.group(1)}/whatsnew/{match.group(1)}.html"]
        return []

    @staticmethod
    def _requires_external_sources(user_input: str) -> bool:
        lowered = user_input.casefold()
        markers = (
            "最新", "当前", "现在", "版本", "发布", "文档", "官方", "新闻", "价格",
            "特性", "资料", "latest", "current", "release", "documentation", "news",
        )
        return any(marker in lowered for marker in markers)

    def _decide(self, user_input: str, task_id: str) -> dict[str, Any]:
        try:
            response = self.model.generate(GenerationRequest(
                prompt=(
                    f"用户问题：{user_input}\n当前没有足够本地知识。判断是否确实需要互联网资料。"
                    "创作、闲聊、数学和不需要实时事实的问题不检索。只输出"
                    "{\"need_research\":true,\"query\":\"简洁检索词\",\"reason\":\"原因\",\"confidence\":0.0}"
                ),
                system_prompt="你是奇点的研究决策器。只决定是否查询，不执行搜索，不编造资料。",
                max_tokens=180, temperature=0.0, seed=self.seed,
                metadata={"task_id": task_id, "purpose": "auto_research_decision"},
            ))
            payload = extract_json_object(response.text)
            needed = bool(payload.get("need_research", False))
            confidence = max(0.0, min(float(payload.get("confidence", 0.0)), 1.0))
            query = str(payload.get("query", "")).strip()
            if needed and confidence >= 0.6 and query:
                return {"needed": True, "query": query, "reason": str(payload.get("reason", "缺少本地资料"))}
            return {"needed": False, "reason": "模型判断无需联网或置信度不足"}
        except Exception:
            return {"needed": False, "reason": "研究决策失败，保持本地模式"}
