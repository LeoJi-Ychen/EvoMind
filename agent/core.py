from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Callable

from agent.cognition import SingularityCore
from agent.types import StepRecord, TaskResult, TaskStatus
from agent.utils import local_timestamp
from configs.settings import AgentConfig
from dialogue.manager import DialogueManager, DialogueReply
from decision.semantic_policy import SemanticPolicy
from evaluation.model_evaluator import ModelResultEvaluator
from execution.executor import TaskExecutor
from knowledge.store import KnowledgeStore
from learning.autonomous import AutonomousTrainingController
from learning.continual import ContinualLearner
from learning.evolution import CodeEvolutionEngine
from learning.experience import ExperienceStore
from learning.policy import BrainPolicy
from learning.promotion import CandidatePromotionPolicy
from learning.weight_training import LoRAWeightTrainer, WeightTrainingConfig
from memory.conversation import ConversationMemory
from memory.long_term import LongTermMemory
from memory.summarizer import ModelConversationSummarizer
from memory.short_term import ShortTermMemory
from models.base import BaseModel, ModelRegistry, ModelRequest, ModelResponse
from models.generative import BaseGenerativeModel
from models.local_gguf import GGUFSettings, LocalGGUFModel
from models.local_server import LlamaServerSettings, LocalLlamaServerModel
from models.local_transformers import HFSettings, LocalTransformersModel
from models.rule_based import RuleBasedModel
from multimodal.hub import SpecialistModelHub
from multimodal.studio import MediaStudio
from network.client import SafeWebClient
from perception.parser import Perception
from perception.semantic import SemanticAnalysis, SemanticPreprocessor
from planning.model_planner import ModelFirstPlanner
from planning.planner import Planner
from reasoning.base import Insight, ReasoningContext, Thought, ThoughtModule
from reasoning.coordinator import ReasoningCoordinator
from reasoning.ensemble import BrainEnsemble, EnsembleResult
from reasoning.modules import (
    KnowledgeAssociationModule,
    LanguageAnalysisModule,
    MemoryAssociationModule,
    ReflectionAnalysisModule,
    RiskAnalysisModule,
)
from reasoning.registry import ThoughtModuleRegistry
from research.coordinator import AutoResearchCoordinator, ResearchResult
from tools.base import BaseTool, ToolContext
from tools.calculator import CalculatorTool
from tools.file_tools import FileReadTool, FileSearchTool, FileWriteTool
from tools.history_tool import TaskHistoryTool
from tools.knowledge_tool import KnowledgeTool
from tools.local_tools import DateTimeTool, SystemInfoTool
from tools.media_tools import (
    AudioGenerateTool,
    AudioTranscribeTool,
    ImageAnalyzeTool,
    ImageGenerateTool,
    LongTextSummaryTool,
    NarrativeWriteTool,
    AudioBookGenerateTool,
    VideoAnalyzeTool,
    VideoGenerateTool,
)
from tools.memory_tool import MemoryTool
from tools.registry import ToolRegistry
from tools.security import PathPolicy
from tools.web_tools import WebFetchTool, WebLearnTool, WebSearchTool


class LocalAgent:
    def __init__(
        self,
        config: AgentConfig,
        model_registry: ModelRegistry | None = None,
        tool_registry: ToolRegistry | None = None,
        confirmation_handler: Callable[[str], bool] | None = None,
    ) -> None:
        self.config = config
        self.config.ensure_directories()
        self.logger = logging.getLogger(f"local_ai.instance_{id(self)}")
        self.logger.propagate = False
        self._configure_logging()
        for warning in config.warnings:
            self.logger.warning(warning)
        self.perception = Perception(config.values["max_input_length"])
        self.short_term = ShortTermMemory(config.values["short_term_memory_capacity"])
        self.long_term = LongTermMemory(config.database_path)
        self.knowledge = KnowledgeStore(config.knowledge_path)
        self.experience = ExperienceStore(config.experience_database_path)
        self.conversation = ConversationMemory(
            config.conversation_database_path,
            config.values["conversation_compress_threshold"],
            config.values["conversation_keep_recent"],
            config.values["conversation_summary_max_chars"],
        )
        self.learner = ContinualLearner(
            config.learning_database_path, self.knowledge, self.experience,
            auto_promote=config.values["learning_auto_promote"],
            review_after_days=config.values["learning_review_after_days"],
        )
        self.path_policy = PathPolicy(config.workspace_dir, config.allowed_directories)
        self.media_hub = SpecialistModelHub(self._unload_main_model, self._reload_main_model)
        self.brain_policy = BrainPolicy(config.brain_policy_path)
        self.evolution = CodeEvolutionEngine(config.evolution_directory)
        base_modules: list[ThoughtModule] = [
            LanguageAnalysisModule(), MemoryAssociationModule(), KnowledgeAssociationModule(),
            ReflectionAnalysisModule(), RiskAnalysisModule(),
        ]
        self.thought_modules = ThoughtModuleRegistry(config.thought_modules_path, base_modules)
        self.reasoning = ReasoningCoordinator(
            base_modules,
            max_workers=config.values["reasoning_max_workers"],
            module_timeout_seconds=config.values["reasoning_module_timeout_seconds"],
        )
        self.dialogue = DialogueManager(
            config.values["agent_name"], self.learner,
            network_enabled=config.values["network_enabled"],
            auto_observe=config.values["learning_auto_observe"],
        )
        self.web_client = SafeWebClient(
            enabled=config.values["network_enabled"],
            timeout_seconds=config.values["network_timeout_seconds"],
            max_bytes=config.values["network_max_bytes"],
            allowed_domains=config.values["network_allowed_domains"],
            allow_http=config.values["network_allow_http"],
            allow_private_addresses=config.values["network_allow_private_addresses"],
            allowed_ports=config.values["network_allowed_ports"],
            search_url=config.values["network_search_url"],
        )
        self.rule_router = RuleBasedModel()
        self.models = model_registry or ModelRegistry()
        if "rule_based" not in self.models.names():
            self.models.register("rule_based", RuleBasedModel)
        if "local_gguf" not in self.models.names():
            self.models.register("local_gguf", lambda: LocalGGUFModel(GGUFSettings(
                model_path=config.local_model_path,
                context_size=config.values["local_context_size"],
                gpu_layers=config.values["local_gpu_layers"],
                threads=config.values["local_threads"],
                seed=config.values["brain_seed"],
                max_tokens=config.values["local_max_tokens"],
            )))
        if "local_llama_server" not in self.models.names():
            self.models.register("local_llama_server", lambda: LocalLlamaServerModel(LlamaServerSettings(
                executable_path=self.config.resolve(self.config.values["llama_server_executable"]),
                model_path=self.config.resolve(self.config.values["server_model_path"]),
                context_size=self.config.values["local_context_size"],
                gpu_layers=self.config.values["local_gpu_layers"],
                threads=self.config.values["local_threads"],
                enable_thinking=self.config.values["llama_server_enable_thinking"],
            )))
        if "local_transformers" not in self.models.names():
            self.models.register("local_transformers", lambda: LocalTransformersModel(HFSettings(
                model_path=config.hf_model_path, adapter_path=config.hf_adapter_path,
                max_tokens=config.values["local_max_tokens"], seed=config.values["brain_seed"],
            )))
        self.tools = tool_registry or self._build_default_tools()
        self.planner = Planner()
        self.executor = TaskExecutor(
            self.tools,
            max_steps=config.values["max_task_steps"],
            max_retries=config.values["max_retries"],
            timeout_seconds=float(config.values["task_timeout_seconds"]),
        )
        self.ensemble: BrainEnsemble | None = None
        self.cognition: SingularityCore | None = None
        self.semantic_preprocessor: SemanticPreprocessor | None = None
        self.semantic_policy: SemanticPolicy | None = None
        self.model_first_planner: ModelFirstPlanner | None = None
        self.model_result_evaluator: ModelResultEvaluator | None = None
        self.model_summarizer: ModelConversationSummarizer | None = None
        self.auto_researcher: AutoResearchCoordinator | None = None
        self.model: BaseModel = self.models.create(config.values["model_type"])
        self._configure_ensemble()
        self.confirmation_handler = confirmation_handler
        self._cancellation = threading.Event()
        self._model_resource_lock = threading.RLock()
        self._closed = False
        self.autonomous = AutonomousTrainingController(
            self,
            enabled=config.values["autonomous_training_enabled"],
            min_samples=config.values["autonomous_training_min_samples"],
            max_steps=config.values["autonomous_training_max_steps"],
            state_path=config.resolve(config.values["autonomous_training_state_path"]),
        )
        self.logger.info("奇点初始化完成，模型=%s，工具=%s", self.model.architecture, self.tools.names())

    def _configure_ensemble(self) -> None:
        previous = self.ensemble
        previous_cognition = self.cognition
        if isinstance(self.model, BaseGenerativeModel):
            self.ensemble = BrainEnsemble(
                self.model, self.brain_policy,
                max_workers=self.config.values["brain_max_workers"],
                max_tokens=self.config.values["brain_candidate_max_tokens"],
                timeout_seconds=self.config.values["brain_timeout_seconds"],
                seed=self.config.values["brain_seed"],
                critic_enabled=self.config.values["brain_critic_enabled"],
            )
            self.cognition = SingularityCore(
                self.model, self.ensemble, self.config.values["creative_max_tokens"]
            )
            self.semantic_preprocessor = SemanticPreprocessor(
                self.model,
                self.config.resolve(self.config.values["management_rules_path"]),
                seed=self.config.values["brain_seed"],
            )
            self.semantic_policy = SemanticPolicy(self.semantic_preprocessor.rules)
            self.model_first_planner = ModelFirstPlanner(
                self.model, self.semantic_preprocessor.rules,
                max_steps=self.config.values["model_planner_max_steps"],
                seed=self.config.values["brain_seed"],
            )
            self.model_result_evaluator = ModelResultEvaluator(
                self.model, seed=self.config.values["brain_seed"]
            )
            self.model_summarizer = ModelConversationSummarizer(
                self.model, seed=self.config.values["brain_seed"]
            )
            self.auto_researcher = AutoResearchCoordinator(
                self.model, self.tools.get("web_search"), self.tools.get("web_fetch"), self.learner,
                enabled=self.config.values["network_auto_research"] and self.config.values["network_enabled"],
                auto_learn=self.config.values["network_auto_learn"],
                max_results=self.config.values["network_auto_max_results"],
                fetch_pages=self.config.values["network_auto_fetch_pages"],
                seed=self.config.values["brain_seed"],
            )
        else:
            self.ensemble = None
            self.cognition = None
            self.semantic_preprocessor = None
            self.semantic_policy = None
            self.model_first_planner = None
            self.model_result_evaluator = None
            self.model_summarizer = None
            self.auto_researcher = None
        if previous:
            previous.close()
        if previous_cognition:
            previous_cognition.close()

    def _build_default_tools(self) -> ToolRegistry:
        registry = ToolRegistry()
        tools: list[BaseTool] = [
            CalculatorTool(), DateTimeTool(),
            FileReadTool(self.path_policy, self.config.values["max_file_read_bytes"]),
            FileWriteTool(
                self.path_policy, self.config.values["max_file_write_bytes"],
                self.config.values["confirm_file_overwrite"],
            ),
            FileSearchTool(self.path_policy),
            KnowledgeTool(self.knowledge, self.path_policy, self.config.values["confirm_destructive_operations"]),
            MemoryTool(
                self.long_term, self.path_policy,
                self.config.values["confirm_destructive_operations"],
                self.config.values["confirm_file_overwrite"],
            ),
            SystemInfoTool(), TaskHistoryTool(self.experience),
            ImageAnalyzeTool(self.path_policy, self.media_hub, self.config.resolve(self.config.values["vision_model_path"])),
            VideoAnalyzeTool(self.path_policy, self.media_hub, self.config.resolve(self.config.values["vision_model_path"])),
            AudioTranscribeTool(self.path_policy, self.media_hub, self.config.resolve(self.config.values["whisper_model_path"])),
            LongTextSummaryTool(self.path_policy, lambda: self.model),
            NarrativeWriteTool(self.path_policy, lambda: self.model),
            AudioBookGenerateTool(self.path_policy, lambda: self.model, MediaStudio(
                self.media_hub, lambda: self.model,
                self.config.resolve(self.config.values["image_generation_model_path"]),
                self.config.resolve(self.config.values["tts_model_path"]),
            )),
            ImageGenerateTool(self.path_policy, MediaStudio(
                self.media_hub, lambda: self.model,
                self.config.resolve(self.config.values["image_generation_model_path"]),
                self.config.resolve(self.config.values["tts_model_path"]),
            )),
            AudioGenerateTool(self.path_policy, MediaStudio(
                self.media_hub, lambda: self.model,
                self.config.resolve(self.config.values["image_generation_model_path"]),
                self.config.resolve(self.config.values["tts_model_path"]),
            )),
            VideoGenerateTool(self.path_policy, MediaStudio(
                self.media_hub, lambda: self.model,
                self.config.resolve(self.config.values["image_generation_model_path"]),
                self.config.resolve(self.config.values["tts_model_path"]),
            )),
            WebSearchTool(self.web_client), WebFetchTool(self.web_client),
            WebLearnTool(self.web_client, self.learner),
        ]
        for tool in tools:
            registry.register(tool, enabled=self.config.tool_enabled(tool.name))
        return registry

    def _unload_main_model(self) -> bool:
        if isinstance(self.model, BaseGenerativeModel) and self.model.status()["state"] == "loaded":
            self.model.unload()
            return True
        return False

    def _reload_main_model(self) -> None:
        self.model.load()

    def _configure_logging(self) -> None:
        self.logger.handlers.clear()
        self.config.log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(self.config.log_file, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        self.logger.addHandler(handler)
        self.set_debug(self.config.values["debug"] or self.config.values["log_level"] == "DEBUG")

    def set_debug(self, enabled: bool) -> None:
        self.config.values["debug"] = enabled
        level = logging.DEBUG if enabled else getattr(logging, self.config.values["log_level"], logging.INFO)
        self.logger.setLevel(level)
        for handler in self.logger.handlers:
            handler.setLevel(level)

    def run(self, user_input: str, on_step: Callable[[StepRecord], None] | None = None) -> TaskResult:
        with self._model_resource_lock:
            return self._run_with_model_resources(user_input, on_step)

    def _run_with_model_resources(self, user_input: str, on_step: Callable[[StepRecord], None] | None = None) -> TaskResult:
        if self._closed:
            raise RuntimeError("Agent 已关闭")
        self._cancellation.clear()
        task_id = uuid.uuid4().hex[:12]
        thought = Thought(user_input)
        dialogue_reply: DialogueReply | None = None
        ensemble_result: EnsembleResult | None = None
        creative_result = None
        semantic_analysis: SemanticAnalysis | None = None
        model_plan = None
        model_evaluation = None
        research_result: ResearchResult | None = None
        research_records: list[StepRecord] = []
        self.short_term.add("user", user_input, task_id=task_id)
        try:
            perception = self.perception.parse(user_input)
            context = self.short_term.context(limit=10)
            thought = self.reasoning.think(
                ReasoningContext(
                    text=user_input, short_term=context, long_term=self.long_term,
                    knowledge=self.knowledge, conversation=self.conversation, task_id=task_id,
                ),
                extra_modules=self.thought_modules.enabled_modules(),
            )
            if self.semantic_preprocessor and self.config.values["semantic_preprocessing_enabled"] and perception.segments:
                semantic_analysis = self.semantic_preprocessor.preprocess(
                    user_input, context, self.conversation, thought, task_id
                )
                perception = self.perception.parse(semantic_analysis.standalone_input)
            if self.auto_researcher and self.config.values["network_auto_research"]:
                research_result = self.auto_researcher.research(user_input, semantic_analysis, thought, task_id)
                if research_result.needed:
                    self._integrate_research(thought, research_result)
                    research_records = self._research_records(research_result)
            if self._should_use_model_planner(semantic_analysis):
                model_plan = self.model_first_planner.plan(
                    user_input, semantic_analysis, thought, self.tools.names(), task_id
                )
            if model_plan and model_plan.applied and model_plan.mode == "creative":
                predictions = [ModelResponse("creative", model_plan.confidence, {
                    "kind": model_plan.creative_kind, "instruction": user_input,
                }, source_text=user_input, reasoning="模型规划创作")]
            elif model_plan and model_plan.applied and model_plan.mode == "cognitive":
                predictions = [ModelResponse("dialogue", model_plan.confidence, source_text=user_input)]
            elif model_plan and model_plan.applied and model_plan.mode == "execute":
                predictions = []
            else:
                predictions = [
                    self._predict_segment(ModelRequest(
                        text=segment.text, intent_hint=segment.intent_hint,
                        parameters={
                            **segment.parameters, "parallel_reasoning": thought.to_dict(),
                            "available_tools": self.tools.names(),
                        }, context=context,
                    ), semantic_analysis if len(perception.segments) == 1 else None)
                    for segment in perception.segments
                ]
            if len(predictions) == 1 and predictions[0].intent == "creative" and self.cognition:
                creative_result = self.cognition.create(
                    user_input, predictions[0].parameters["kind"], thought, task_id
                )
                predictions = [ModelResponse(
                    "dialogue", 0.85,
                    {"response": creative_result.text, "supported": True},
                    source_text=user_input, reasoning="奇点内置多阶段创作核心",
                )]
            elif len(predictions) == 1 and predictions[0].intent in {"unknown", "dialogue"} and perception.segments:
                if self.cognition:
                    ensemble_result = self.cognition.respond(user_input, thought, task_id)
                    dialogue_reply = DialogueReply(ensemble_result.text)
                    if self.config.values["learning_auto_observe"]:
                        dialogue_reply.learning = self.learner.observe(user_input, task_id)
                elif predictions[0].intent == "unknown":
                    dialogue_reply = self.dialogue.respond(user_input, thought, task_id)
                if dialogue_reply:
                    predictions = [ModelResponse(
                        "dialogue", 0.7,
                        {"response": dialogue_reply.text, "supported": dialogue_reply.supported},
                        source_text=user_input,
                        reasoning="多脑本地生成与融合" if ensemble_result else "并行分析后的本地对话回退",
                    )]
            if model_plan and model_plan.applied and model_plan.mode == "execute":
                plan = model_plan.task_plan
            else:
                if not predictions:
                    predictions = [ModelResponse("unknown", 0.0, source_text=user_input, unsupported_reason="输入为空")]
                plan = self.planner.build(predictions)
            result = self.executor.execute(
                plan,
                ToolContext(
                    confirm=self.confirmation_handler, cancellation=self._cancellation,
                    metadata={"user_input": user_input},
                ),
                task_id,
                user_input,
                on_step,
            )
            result.steps = [*research_records, *result.steps]
            if self.config.values["network_fallback_to_local"]:
                self._apply_network_fallback(result, user_input, thought, task_id)
            if self.model_result_evaluator and self.config.values["model_evaluation_enabled"]:
                model_evaluation = self.model_result_evaluator.review(user_input, result)
                if model_evaluation and model_evaluation.get("summary") and result.status == TaskStatus.SUCCESS:
                    result.output = model_evaluation["summary"]
                    if result.metadata.get("network_fallback", {}).get("activated"):
                        result.output = "联网不可用，已自动切换为本地模式。\n" + result.output
            if research_result and research_result.sources and result.status == TaskStatus.SUCCESS:
                sources = "\n".join(
                    f"- {source.get('title') or source.get('url')}：{source.get('url')}"
                    for source in research_result.sources
                )
                result.output += f"\n\n资料来源：\n{sources}"
        except KeyboardInterrupt:
            self._cancellation.set()
            result = TaskResult(task_id, user_input, TaskStatus.CANCELLED, "任务已被用户中断", error="用户中断")
        except Exception as exc:
            self.logger.exception("任务 %s 未捕获异常", task_id)
            result = TaskResult(task_id, user_input, TaskStatus.FAILED, f"任务失败：{exc}", error=str(exc))
        result.metadata["reasoning"] = thought.to_dict()
        if semantic_analysis:
            result.metadata["semantic_analysis"] = semantic_analysis.to_dict()
        if research_result:
            result.metadata["auto_research"] = research_result.to_dict()
        if model_plan:
            result.metadata["model_plan"] = model_plan.to_dict()
        if model_evaluation:
            result.metadata["model_evaluation"] = model_evaluation
        if ensemble_result:
            result.metadata["ensemble"] = ensemble_result.to_dict()
        if creative_result:
            result.metadata["creative"] = creative_result.to_dict()
        if dialogue_reply and dialogue_reply.learning:
            result.metadata["learning"] = dialogue_reply.learning
        self.short_term.add_task(result)
        try:
            self.experience.record_task(result)
        except Exception as exc:
            self.logger.error("任务经验保存失败：%s", exc)
            result.output += f"\n警告：任务历史保存失败（{exc}）"
        try:
            self.conversation.record("user", user_input, task_id=task_id)
            self.conversation.record("assistant", result.output, kind=result.status.value, task_id=task_id)
            result.metadata["conversation"] = self.conversation.stats()
            compressed = self.conversation.last_compression
            if compressed and self.model_summarizer and self.config.values["model_memory_summary_enabled"]:
                try:
                    events = self.conversation.events_for_summary(
                        compressed["first_event_id"], compressed["last_event_id"],
                    )
                    summary = self.model_summarizer.summarize(events)
                    self.conversation.update_summary(compressed["summary_id"], summary)
                    result.metadata["model_memory_summary"] = {
                        "applied": True, "summary_id": compressed["summary_id"]
                    }
                except Exception as exc:
                    result.metadata["model_memory_summary"] = {
                        "applied": False, "error": str(exc), "fallback": "保留确定性摘要与全部原文"
                    }
        except Exception as exc:
            self.logger.error("对话记忆保存失败：%s", exc)
            result.output += f"\n警告：对话记忆保存失败（{exc}）"
        self.logger.info("任务 %s 状态=%s 输出=%s", task_id, result.status.value, result.output)
        return result

    @staticmethod
    def _integrate_research(thought: Thought, research: ResearchResult) -> None:
        evidence = [
            {
                "id": f"web:{index}", "title": source.get("title"),
                "content": source.get("content"), "source": source.get("url"),
                "relevance": 1.0, "authority": source.get("authority"), "type": "auto_research",
            }
            for index, source in enumerate(research.sources, 1)
        ]
        if not evidence:
            return
        knowledge = thought.by_module("knowledge_association")
        if knowledge is None:
            knowledge = Insight("knowledge_association", "自动联网获得资料", 0.75, [])
            thought.insights.append(knowledge)
        memory = thought.by_module("memory_association")
        if memory and research.sources:
            memory.evidence = [item for item in memory.evidence if item.get("type") == "long_term"]
            memory.summary = "已隔离未验证的历史对话答案，优先采用新检索证据"
        knowledge.evidence.extend(evidence)
        knowledge.summary = f"本地知识与自动研究共 {len(knowledge.evidence)} 条依据"
        knowledge.confidence = max(knowledge.confidence, 0.75)

    @staticmethod
    def _research_records(research: ResearchResult) -> list[StepRecord]:
        records = []
        for index, (tool, arguments, attempt) in enumerate(research.attempts, 1):
            records.append(StepRecord(
                f"research_{index}", tool, arguments,
                status=TaskStatus.SUCCESS if attempt.success else TaskStatus.FAILED,
                attempts=[attempt], started_at=local_timestamp(), finished_at=local_timestamp(),
                error=attempt.error,
            ))
        return records

    def _should_use_model_planner(self, analysis: SemanticAnalysis | None) -> bool:
        if (
            not analysis or not analysis.applied or analysis.needs_clarification
            or not self.model_first_planner or not self.config.values["model_planning_enabled"]
        ):
            return False
        route = self.semantic_policy.route(analysis, self.tools.names()) if self.semantic_policy else None
        return not route or route.intent != "semantic_dialogue"

    def _predict_segment(
        self, request: ModelRequest, semantic_analysis: SemanticAnalysis | None = None
    ) -> ModelResponse:
        if semantic_analysis and semantic_analysis.applied and self.semantic_policy:
            semantic_route = self.semantic_policy.route(semantic_analysis, self.tools.names())
            if semantic_route:
                return semantic_route
        if isinstance(self.model, BaseGenerativeModel):
            deterministic = self.rule_router.predict(request)
            if deterministic.intent != "unknown":
                return deterministic
        prediction = self.model.predict(request)
        if prediction.intent.startswith("tool:") and self.semantic_policy:
            tool = prediction.intent[5:]
            arguments = self.semantic_policy._normalize_arguments(
                tool, prediction.intent, dict(prediction.parameters)
            )
            if arguments is None:
                return ModelResponse(
                    "unknown", 0.0, source_text=request.text,
                    unsupported_reason=f"模型工具参数缺少必需字段：{tool}",
                )
            prediction.parameters = arguments
        return prediction

    def _apply_network_fallback(
        self, result: TaskResult, user_input: str, thought: Thought, task_id: str
    ) -> None:
        failed_attempts = [
            attempt for step in result.steps if step.tool_name and step.tool_name.startswith("web_")
            for attempt in step.attempts if not attempt.success and attempt.code == "NETWORK_ERROR"
        ]
        if not failed_attempts:
            return
        local_input = re.sub(
            r"^(?:联网检索|联网搜索|联网查阅|联网学习|学习网页|web search|fetch url|learn url)\s*",
            "", user_input, flags=re.IGNORECASE,
        ).strip() or user_input
        original_error = failed_attempts[0].error
        try:
            local_thought = self.reasoning.think(ReasoningContext(
                text=local_input, short_term=self.short_term.context(limit=10),
                long_term=self.long_term, knowledge=self.knowledge,
                conversation=self.conversation, task_id=task_id,
            ), extra_modules=self.thought_modules.enabled_modules())
            if self.ensemble:
                local_answer = self.cognition.respond(local_input, local_thought, task_id).text
            else:
                knowledge = local_thought.by_module("knowledge_association")
                memory = local_thought.by_module("memory_association")
                if knowledge and knowledge.evidence:
                    best = knowledge.evidence[0]
                    local_answer = f"本地知识《{best.get('title')}》：{best.get('content')}（来源：{best.get('source')}）"
                elif memory and memory.evidence:
                    local_answer = f"本地记忆参考：{memory.evidence[0].get('content')}"
                else:
                    local_answer = "本地知识和记忆中没有足够依据回答该资料请求；未编造联网结果。"
            result.status = TaskStatus.SUCCESS
            result.output = f"联网不可用，已自动切换为本地模式。\n{local_answer}"
            result.error = None
            result.steps.append(StepRecord(
                "offline_fallback", None, {"reason": original_error},
                status=TaskStatus.SUCCESS, started_at=local_timestamp(), finished_at=local_timestamp(),
            ))
            result.metadata["network_fallback"] = {
                "activated": True, "reason": original_error, "mode": "local_model_or_knowledge"
            }
        except Exception as exc:
            result.output += f"\n联网失败，且本地回退失败：{exc}"
            result.metadata["network_fallback"] = {
                "activated": False, "reason": original_error, "fallback_error": str(exc)
            }

    def cancel(self) -> None:
        self._cancellation.set()

    def switch_model(self, name: str) -> None:
        with self._model_resource_lock:
            self._switch_model_with_resources(name)

    def _switch_model_with_resources(self, name: str) -> None:
        candidate = self.models.create(name)
        previous = self.model
        self.model = candidate
        self._configure_ensemble()
        self.config.values["model_type"] = name
        previous.unload()
        self.logger.info("模型已切换为 %s", name)

    def feedback(self, task_id: str, rating: int, comment: str = "") -> dict:
        saved = self.experience.add_feedback(task_id, rating=rating, comment=comment)
        task = self.experience.get_task(task_id)
        reasoning = task.get("metadata", {}).get("reasoning", {})
        derived = self.thought_modules.derive_from_feedback(task_id, rating, reasoning)
        if derived:
            saved["derived_thought_module"] = derived
        ensemble = task.get("metadata", {}).get("ensemble")
        if ensemble:
            brain = ensemble["selected_brain"]
            saved["brain_policy"] = {
                "brain": brain, "new_weight": self.brain_policy.update(brain, rating, task_id),
                "scope": "候选选择策略，不是神经网络权重",
            }
        if rating <= 2 and isinstance(self.model, BaseGenerativeModel) and self.config.values["evolution_auto_propose"]:
            try:
                saved["code_evolution_proposal"] = self.propose_evolution(
                    comment or f"分析任务 {task_id} 的负面反馈并提出只读思考模块改进"
                )
            except Exception as exc:
                saved["code_evolution_warning"] = str(exc)
        self.autonomous.notify()
        return saved

    def correct(self, task_id: str, correction: str) -> dict:
        if not correction.strip():
            raise ValueError("纠正结果不能为空")
        saved = self.experience.add_feedback(task_id, correction=correction.strip())
        learned = self.learner.propose(
            f"任务 {task_id} 的用户纠正结果：{correction.strip()}",
            source_type="user", source_ref=f"correction:{task_id}",
        )
        saved["learning_candidate_id"] = learned["candidate"]["id"]
        self.autonomous.notify()
        return saved

    def learn(self, statement: str) -> dict:
        return self.learner.propose(statement, source_type="user", source_ref="cli")

    def review_learning(self) -> dict:
        return {"verification": self.learner.verify_all(), "reflection": self.learner.reflect()}

    def propose_evolution(self, requirement: str) -> dict:
        if not isinstance(self.model, BaseGenerativeModel):
            raise RuntimeError("当前规则模型不能生成代码提案；请切换到已加载的本地生成模型")
        with self._model_resource_lock:
            return self.evolution.propose_from_model(self.model, requirement, uuid.uuid4().hex[:12])

    def optimize_weights(self, samples: str | Path, max_steps: int | None = None) -> dict:
        with self._model_resource_lock:
            return self._optimize_weights_with_resources(samples, max_steps)

    def _optimize_weights_with_resources(self, samples: str | Path, max_steps: int | None = None) -> dict:
        sample_path = self.path_policy.resolve(samples, must_exist=True)
        output = self.config.training_output_directory / f"run_{uuid.uuid4().hex[:12]}"
        trainer = LoRAWeightTrainer(WeightTrainingConfig(
            base_model_path=self.config.training_model_path,
            samples_path=sample_path,
            output_directory=output,
            max_length=self.config.values["training_max_length"],
            learning_rate=self.config.values["training_learning_rate"],
            epochs=self.config.values["training_epochs"],
            max_steps=max_steps or self.config.values["training_max_steps"],
            lora_rank=self.config.values["training_lora_rank"],
            lora_alpha=self.config.values["training_lora_alpha"],
            lora_dropout=self.config.values["training_lora_dropout"],
        ))
        should_reload = isinstance(self.model, BaseGenerativeModel) and self.model.status()["state"] == "loaded"
        if should_reload:
            self.model.unload()
        try:
            return trainer.train()
        finally:
            if should_reload:
                self.model.load()

    def evaluate_candidate_promotion(self, report: dict) -> dict:
        decision = CandidatePromotionPolicy.evaluate(
            report, self.model.architecture, self.config.training_model_path,
            self.config.hf_model_path, self.config.values["autonomous_promotion_enabled"],
        )
        if not decision["eligible"]:
            self._record_promotion(decision)
            return decision
        candidate = Path(report["output_directory"]).resolve()
        candidate.relative_to(self.config.training_output_directory.resolve())
        environment = dict(os.environ, LOCALAI_RUN_REAL_MODEL_TESTS="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        completed = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
            cwd=self.config.project_root, capture_output=True, text=True,
            timeout=180, env=environment, check=False,
        )
        if completed.returncode != 0:
            decision.update(
                action="rejected_regression_failure",
                regression_output=(completed.stdout + completed.stderr)[-2000:],
            )
            self._record_promotion(decision)
            return decision
        previous = {
            "model_type": self.config.values["model_type"],
            "hf_adapter_path": self.config.values.get("hf_adapter_path", ""),
        }
        backup = self.config.project_root / "data" / f"config_backup_{uuid.uuid4().hex[:12]}.json"
        backup.write_text(json.dumps(self.config.values, ensure_ascii=False, indent=2), encoding="utf-8")
        self.config.values["hf_adapter_path"] = str(candidate)
        self.config.values["model_type"] = "local_transformers"
        self.switch_model("local_transformers")
        if self.config.source_path:
            self.config.save(self.config.source_path)
        decision.update(action="activated", previous=previous, config_backup=str(backup))
        self._record_promotion(decision)
        return decision

    def rollback_last_promotion(self) -> dict:
        path = self.config.project_root / "data" / "training_promotions.json"
        history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        rolled_back = {item.get("candidate") for item in history if item.get("action") == "rolled_back"}
        activated = next(
            (item for item in reversed(history)
             if item.get("action") == "activated" and item.get("candidate_directory") not in rolled_back),
            None,
        )
        if not activated:
            raise ValueError("没有可回滚的已激活训练候选")
        previous = activated["previous"]
        self.config.values["model_type"] = previous["model_type"]
        self.config.values["hf_adapter_path"] = previous.get("hf_adapter_path", "")
        self.switch_model(previous["model_type"])
        if self.config.source_path:
            self.config.save(self.config.source_path)
        record = {"action": "rolled_back", "candidate": activated.get("candidate_directory"), "previous": previous}
        self._record_promotion(record)
        return record

    def _record_promotion(self, record: dict) -> None:
        path = self.config.project_root / "data" / "training_promotions.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        history.append({**record, "recorded_at": local_timestamp()})
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(history[-100:], ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def export_samples(self, destination: str | Path) -> tuple[int, Path]:
        path = self.path_policy.resolve(destination)
        if (
            path.exists()
            and self.config.values["confirm_file_overwrite"]
            and not (self.confirmation_handler and self.confirmation_handler(f"确认覆盖样本导出文件 {path.name}？"))
        ):
            raise PermissionError("用户未确认覆盖，样本导出已取消")
        count = self.experience.export_jsonl(path)
        return count, path

    def clear_session(self) -> None:
        self.short_term.clear()

    def status(self) -> dict:
        try:
            conversation = self.conversation.stats()
        except Exception as exc:
            conversation = {"error": str(exc)}
        return {
            "agent_name": self.config.values["agent_name"],
            "model": self.model.status(),
            "tools": self.tools.names(),
            "short_term_events": len(self.short_term),
            "conversation": conversation,
            "derived_thought_modules": self.thought_modules.list(),
            "brain_policy": self.brain_policy.status(),
            "multi_brain_enabled": self.ensemble is not None,
            "cognitive_core": self.cognition.status() if self.cognition else None,
            "semantic_preprocessing": {
                "enabled": self.config.values["semantic_preprocessing_enabled"],
                "model_backed": self.semantic_preprocessor is not None,
                "management_rules": self.semantic_preprocessor.rules if self.semantic_preprocessor else None,
            },
            "media_hub": self.media_hub.status(),
            "model_dominant_pipeline": {
                "planning": self.config.values["model_planning_enabled"],
                "evaluation": self.config.values["model_evaluation_enabled"],
                "memory_summary": self.config.values["model_memory_summary_enabled"],
            },
            "autonomous_training": self.autonomous.status(),
            "network_enabled": self.config.values["network_enabled"],
            "config_warnings": list(self.config.warnings),
        }

    def close(self) -> None:
        if self._closed:
            return
        self.autonomous.close()
        with self._model_resource_lock:
            self._close_with_resources()

    def _close_with_resources(self) -> None:
        self._cancellation.set()
        if self.ensemble:
            self.ensemble.close()
        if self.cognition:
            self.cognition.close()
        self.reasoning.close()
        self.model.unload()
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)
        self._closed = True

    def __enter__(self) -> LocalAgent:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
