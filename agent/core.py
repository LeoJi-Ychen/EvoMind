from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from agent.cognition import EvoMindCore
from agent.progress import ProgressEvent
from agent.types import StepRecord, TaskResult, TaskStatus
from agent.utils import local_timestamp
from artifacts.store import ArtifactStore
from configs.settings import AgentConfig
from contexts.benchmark import ContextBenchmark
from contexts.tiered import TieredContextManager, TieredContextStore
from dialogue.manager import DialogueManager, DialogueReply
from decision.semantic_policy import SemanticPolicy
from evaluation.model_evaluator import ModelResultEvaluator
from execution.executor import TaskExecutor
from execution.module_bus import CognitiveModule, CognitiveModuleBus
from execution.watchdog import ExecutionWatchdog
from knowledge.store import KnowledgeStore
from learning.autonomous import AutonomousTrainingController
from learning.continual import ContinualLearner
from learning.evolution import CodeEvolutionEngine
from learning.experience import ExperienceStore
from learning.policy import BrainPolicy
from learning.promotion import CandidatePromotionPolicy
from learning.reflection import IterationEngine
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
from multimodal.coordinator import MediaCoordinator
from multimodal.hub import SpecialistModelHub
from multimodal.native_video import NativeVideoBackend
from multimodal.pixelart import PixelArtProcessor
from multimodal.streaming_text import StreamingT5Encoder
from multimodal.studio import MediaStudio
from network.client import SafeWebClient
from network.external import ExternalGateway, ExternalRequest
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
from tools.base import BaseTool, OperationCancelled, ToolContext, ToolDeadlineExceeded
from tools.calculator import CalculatorTool
from tools.code_tools import CodeWriteTool
from tools.document_tools import DocumentReadTool, DocumentWriteTool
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
    MediaToolBase,
)
from tools.memory_tool import MemoryTool
from tools.music_tools import MusicAnalyzeTool, MusicGenerateTool, SongGenerateTool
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
        cache_home = self.config.project_root / "data" / "hf_home"
        os.environ["HF_HOME"] = str(cache_home)
        os.environ["HF_HUB_CACHE"] = str(cache_home / "hub")
        os.environ.pop("TRANSFORMERS_CACHE", None)
        os.environ["HF_DATASETS_CACHE"] = str(cache_home / "datasets")
        os.environ["HF_XET_CACHE"] = str(cache_home / "xet")
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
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
        self.artifacts = ArtifactStore(
            config.resolve(config.values["artifact_database_path"]), allowed_roots=config.allowed_directories
        )
        self.external_gateway = ExternalGateway(
            config.resolve(config.values["external_gateway_log_path"]),
            confirmation_handler=lambda message: bool(self.confirmation_handler and self.confirmation_handler(message)),
        )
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
        self.tiered_context = None
        if config.values["tiered_context_enabled"]:
            self.tiered_context = TieredContextManager(
                TieredContextStore(config.resolve(config.values["tiered_context_database_path"])),
                hot_token_budget=config.values["context_hot_token_budget"],
                warm_items=config.values["context_warm_items"],
                cold_matches=config.values["context_cold_matches"],
                cache_items=config.values["context_cache_items"],
            )
        self.media_hub = SpecialistModelHub(self._unload_main_model, self._reload_main_model)
        self.media_coordinator = MediaCoordinator(
            self.config.resolve(self.config.values["media_self_models_directory"]),
            enabled=self.config.values["media_self_models_enabled"],
        )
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
            no_progress_seconds=float(config.values["watchdog_stall_seconds"]),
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
            self.models.register("local_llama_server", lambda: self._build_server_model(
                self.config.resolve(self.config.values["server_model_path"])
            ))
        if "qwen3_5_9b" not in self.models.names():
            self.models.register("qwen3_5_9b", lambda: self._build_server_model(
                self.config.resolve(self.config.values["candidate_server_model_path"])
            ))
        if "qwen3_8b" not in self.models.names():
            self.models.register("qwen3_8b", lambda: self._build_server_model(
                self.config.resolve(self.config.values["fallback_server_model_path"])
            ))
        if "qwen25_coder_7b" not in self.models.names():
            self.models.register("qwen25_coder_7b", lambda: self._build_server_model(
                self.config.resolve(self.config.values["coder_model_path"])
            ))
        if "evolite_router" not in self.models.names():
            self.models.register("evolite_router", self._build_evolite_model)
        self.evolite_router: BaseModel | None = None
        if self.config.values["evolite_enabled"] and self.config.resolve(self.config.values["evolite_checkpoint_path"]).is_file():
            try:
                self.evolite_router = self.models.create("evolite_router")
            except Exception as exc:
                self.logger.warning("EvoLite 加载失败，使用主模型回退：%s", exc)
        if "local_transformers" not in self.models.names():
            self.models.register("local_transformers", lambda: LocalTransformersModel(HFSettings(
                model_path=config.hf_model_path, adapter_path=config.hf_adapter_path,
                max_tokens=config.values["local_max_tokens"], seed=config.values["brain_seed"],
            )))
        self._native_backend = None
        self._coder_instance: LocalLlamaServerModel | None = None
        self._media_model_settings_backup: tuple[int, int] | None = None
        self.tools = tool_registry or self._build_default_tools()
        self.module_bus = CognitiveModuleBus()
        self._register_tool_modules()
        self.planner = Planner()
        self.executor = TaskExecutor(
            self.tools,
            max_steps=config.values["max_task_steps"],
            max_retries=config.values["max_retries"],
            max_parallel_steps=config.values["max_parallel_steps"],
            max_cycle_repeats=config.values["max_cycle_repeats"],
            module_bus=self.module_bus,
            timeout_seconds=float(config.values["task_timeout_seconds"]),
            step_timeout_seconds=float(config.values["step_timeout_seconds"]),
        )
        self.iteration_engine = IterationEngine(config.values["max_reflection_attempts"])
        self.ensemble: BrainEnsemble | None = None
        self.cognition: EvoMindCore | None = None
        self.semantic_preprocessor: SemanticPreprocessor | None = None
        self.semantic_policy: SemanticPolicy | None = None
        self.model_first_planner: ModelFirstPlanner | None = None
        self.model_result_evaluator: ModelResultEvaluator | None = None
        self.model_summarizer: ModelConversationSummarizer | None = None
        self.auto_researcher: AutoResearchCoordinator | None = None
        try:
            self.model: BaseModel = self.models.create(
                config.values["model_type"],
                load=not self.config.values["lazy_main_model"] or config.values["model_type"] == "evolite_router",
            )
        except Exception:
            self._close_logging()
            raise
        self._configure_ensemble()
        self._unload_main_if_lazy()
        self.confirmation_handler = confirmation_handler
        self._cancellation = threading.Event()
        self._model_resource_lock = threading.RLock()
        self._closed = False
        self._generation_sink: Callable[[int], None] | None = None
        self._watchdog: ExecutionWatchdog | None = None
        self.autonomous = AutonomousTrainingController(
            self,
            enabled=config.values["autonomous_training_enabled"],
            min_samples=config.values["autonomous_training_min_samples"],
            max_steps=config.values["autonomous_training_max_steps"],
            state_path=config.resolve(config.values["autonomous_training_state_path"]),
        )
        self.logger.info("EvoMind初始化完成，模型=%s，工具=%s", self.model.architecture, self.tools.names())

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
                fast_mode=self.config.values["brain_fast_mode"],
            )
            self.cognition = EvoMindCore(
                self.model, self.ensemble, self.config.values["creative_max_tokens"]
            )
            self.semantic_preprocessor = SemanticPreprocessor(
                self.model,
                self.config.resolve(self.config.values["management_rules_path"]),
                seed=self.config.values["brain_seed"],
                cache_enabled=self.config.values["semantic_cache_enabled"],
            )
            self.semantic_policy = SemanticPolicy(self.semantic_preprocessor.rules)
            self.model_first_planner = ModelFirstPlanner(
                self.model, self.semantic_preprocessor.rules,
                max_steps=self.config.values["model_planner_max_steps"],
                seed=self.config.values["brain_seed"],
                cache_enabled=self.config.values["semantic_cache_enabled"],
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

    def _build_evolite_model(self) -> BaseModel:
        from models.evolite import EvoLiteModel, EvoLiteSettings
        return EvoLiteModel(EvoLiteSettings(
            checkpoint_path=self.config.resolve(self.config.values["evolite_checkpoint_path"]),
            min_confidence=float(self.config.values["evolite_min_confidence"]),
            min_margin=float(self.config.values["evolite_min_margin"]),
        ))

    def _build_server_model(self, model_path: Path) -> LocalLlamaServerModel:
        return LocalLlamaServerModel(LlamaServerSettings(
            executable_path=self.config.resolve(self.config.values["llama_server_executable"]),
            model_path=model_path,
            context_size=self.config.values["local_context_size"],
            gpu_layers=self.config.values["local_gpu_layers"],
            threads=self.config.values["local_threads"],
            request_timeout=self.config.values["model_no_progress_timeout_seconds"],
            startup_timeout=self.config.values["model_no_progress_timeout_seconds"],
            enable_thinking=self.config.values["llama_server_enable_thinking"],
            max_tokens=self.config.values["local_max_tokens"],
        ))

    def _build_default_tools(self) -> ToolRegistry:
        registry = ToolRegistry()
        native_backend = None
        if self.config.values["native_video_enabled"]:
            native_backend = NativeVideoBackend(
                self.config.resolve(self.config.values["native_model_path"]),
                encoder=StreamingT5Encoder(
                    self.config.resolve(self.config.values["native_model_path"]),
                    self.config.resolve(self.config.values["native_embeddings_directory"]),
                    device=self.config.values["native_text_encoder_device"],
                ),
                offload_mode=self.config.values["native_offload_mode"],
                pixel_art=PixelArtProcessor(
                    self.config.values["media_style"] == "pixel_art",
                    self.config.values["media_pixel_palette"], self.config.values["media_pixel_block_size"],
                ),
            )
        self._native_backend = native_backend
        studio = MediaStudio(
            self.media_hub, self._loaded_media_model,
            self.config.resolve(self.config.values["image_generation_model_path"]),
            self.config.resolve(self.config.values["tts_model_path"]),
            data_directory=self.config.resolve(self.config.values["media_data_directory"]),
            temp_directory=self.config.resolve(self.config.values["media_temp_directory"]),
            keep_raw_outputs=self.config.values["media_keep_raw_outputs"],
            coordinator=self.media_coordinator,
            vision_model_path=self.config.resolve(self.config.values["vision_model_path"]),
            native_backend=native_backend,
            native_steps=self.config.values["native_inference_steps"],
            native_width=self.config.values["native_width"],
            native_height=self.config.values["native_height"],
            native_fps=self.config.values["native_frame_rate"],
            music_model_path=self.config.resolve(self.config.values["music_model_path"]),
            style=self.config.values["media_style"],
            pixel_palette=self.config.values["media_pixel_palette"],
            pixel_block_size=self.config.values["media_pixel_block_size"],
        )
        if native_backend is not None:
            native_backend.prompt_compactor = studio._compact_motion_prompt
        code_tool = CodeWriteTool(
            self.path_policy, studio, self._load_coder_model,
            raw_directory=self.config.resolve(self.config.values["media_data_directory"]),
            max_files=self.config.values["code_max_files"],
            max_chunks_per_file=self.config.values["code_max_chunks_per_file"],
            chunk_tokens=self.config.values["code_chunk_max_tokens"],
            execute_tests=self.config.values["code_execute_tests"],
            validation_no_progress_seconds=self.config.values["code_validation_no_progress_seconds"],
        )
        code_tool.output_directory = self.config.resolve(self.config.values["code_output_directory"])
        document_writer = DocumentWriteTool(self.path_policy, self._loaded_generative_model)
        tools: list[BaseTool] = [
            CalculatorTool(), DateTimeTool(), code_tool,
            DocumentReadTool(
                self.path_policy, self.media_hub, self.config.resolve(self.config.values["vision_model_path"]),
            ),
            document_writer,
            MusicAnalyzeTool(
                self.path_policy, self.media_hub,
                self.config.resolve(self.config.values["clap_model_path"]),
                self.config.resolve(self.config.values["whisper_model_path"]),
                self.config.resolve(self.config.values["native_embeddings_directory"]),
            ),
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
            LongTextSummaryTool(self.path_policy, self._loaded_generative_model),
            NarrativeWriteTool(self.path_policy, self._loaded_generative_model, self.tiered_context),
            AudioBookGenerateTool(self.path_policy, self._loaded_generative_model, studio, self.tiered_context),
            ImageGenerateTool(self.path_policy, studio),
            AudioGenerateTool(self.path_policy, studio),
            MusicGenerateTool(self.path_policy, studio), SongGenerateTool(self.path_policy, studio),
            VideoGenerateTool(
                self.path_policy, studio, self.config.values["video_generation_backend"],
                self.config.values["native_num_frames"], self.config.values["native_frame_rate"],
                output_fps=self.config.values["video_output_fps"],
                interpolation_backend=self.config.values["video_interpolation_backend"],
            ),
            WebSearchTool(self.web_client), WebFetchTool(self.web_client),
            WebLearnTool(self.web_client, self.learner),
        ]
        for tool in tools:
            if isinstance(tool, MediaToolBase):
                tool.output_directory = self.config.resolve(self.config.values["media_output_directory"])
            registry.register(tool, enabled=self.config.tool_enabled(tool.name))
        return registry

    def _unload_main_if_lazy(self) -> None:
        if self.config.values["lazy_main_model"] and isinstance(self.model, BaseGenerativeModel):
            self.model.unload()

    def _ensure_model_loaded(self) -> None:
        if isinstance(self.model, BaseGenerativeModel) and self.model.status()["state"] != "loaded":
            if self._generation_sink:
                self._generation_sink(0)
            self.model.load()
            if self.model.status().get("cpu_fallback_after_oom"):
                self.logger.warning("CUDA 显存不足，主模型已回退 CPU；速度会下降，但本地功能保持可用")

    def _loaded_media_model(self) -> BaseGenerativeModel:
        if isinstance(self.model, LocalLlamaServerModel) and self.model.status()["state"] != "loaded":
            if self._media_model_settings_backup is None:
                self._media_model_settings_backup = (
                    self.model.settings.context_size, self.model.settings.gpu_layers,
                )
            self.model.settings.context_size = min(
                self._media_model_settings_backup[0], self.config.values["media_model_context_size"],
            )
            self.model.settings.gpu_layers = self.config.values["media_model_gpu_layers"]
        try:
            return self._loaded_generative_model()
        except Exception:
            self._restore_media_model_settings()
            raise

    def _restore_media_model_settings(self) -> None:
        if self._media_model_settings_backup is not None and isinstance(self.model, LocalLlamaServerModel):
            self.model.settings.context_size, self.model.settings.gpu_layers = self._media_model_settings_backup
            self._media_model_settings_backup = None

    def _unload_main_model(self) -> bool:
        should_reload = isinstance(self.model, BaseGenerativeModel) and self.model.status()["state"] == "loaded"
        if should_reload:
            self.model.unload()
        self._restore_media_model_settings()
        return should_reload

    def _load_coder_model(self) -> BaseGenerativeModel:
        path = self.config.resolve(self.config.values["coder_model_path"])
        if path.is_file():
            if self._coder_instance is None:
                self._coder_instance = self._build_server_model(path)
                self._coder_instance.initialize()
            self._coder_instance.load()
            return self._coder_instance
        return self._loaded_generative_model()

    def _loaded_generative_model(self) -> BaseGenerativeModel:
        self._ensure_model_loaded()
        if not isinstance(self.model, BaseGenerativeModel):
            raise RuntimeError("当前模型不支持本地生成；请切换到生成模型")
        return self.model

    def _reload_main_model(self) -> None:
        if not self.config.values["lazy_main_model"]:
            self.model.load()

    def _configure_logging(self) -> None:
        self.logger.handlers.clear()
        self.config.log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(self.config.log_file, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        self.logger.addHandler(handler)
        logging.getLogger("local_ai.tools").addHandler(handler)
        self.set_debug(self.config.values["debug"] or self.config.values["log_level"] == "DEBUG")

    def _observe_generation(self, count: int) -> None:
        if self._generation_sink:
            self._generation_sink(count)

    def _close_logging(self) -> None:
        tool_logger = logging.getLogger("local_ai.tools")
        for handler in list(self.logger.handlers):
            tool_logger.removeHandler(handler)
            handler.close()
            self.logger.removeHandler(handler)

    def set_debug(self, enabled: bool) -> None:
        self.config.values["debug"] = enabled
        level = logging.DEBUG if enabled else getattr(logging, self.config.values["log_level"], logging.INFO)
        self.logger.setLevel(level)
        for handler in self.logger.handlers:
            handler.setLevel(level)
        tool_logger = logging.getLogger("local_ai.tools")
        tool_logger.setLevel(level)
        for handler in tool_logger.handlers:
            handler.setLevel(level)

    def run(
        self,
        user_input: str,
        on_step: Callable[[StepRecord], None] | None = None,
        on_progress: Callable[[ProgressEvent], None] | None = None,
        _allow_reflection: bool = True,
    ) -> TaskResult:
        with self._model_resource_lock:
            watchdog = ExecutionWatchdog(
                stalled_after_seconds=float(self.config.values["watchdog_stall_seconds"]),
                check_interval_seconds=float(self.config.values["watchdog_check_interval_seconds"]),
            ).start()
            self._watchdog = watchdog
            if isinstance(self.model, BaseGenerativeModel):
                self.model.set_generation_observer(self._observe_generation)
            try:
                return self._run_with_model_resources(user_input, on_step, on_progress, _allow_reflection)
            finally:
                watchdog.stop()
                self._watchdog = None
                self._generation_sink = None
                if isinstance(self.model, BaseGenerativeModel):
                    self.model.set_generation_observer(None)

    def _run_with_model_resources(
        self,
        user_input: str,
        on_step: Callable[[StepRecord], None] | None = None,
        on_progress: Callable[[ProgressEvent], None] | None = None,
        _allow_reflection: bool = True,
    ) -> TaskResult:
        run_started = time.monotonic()
        task_started_at = local_timestamp()
        self._register_tool_modules()
        task_timeout = float(self.config.values["task_timeout_seconds"])
        deadline = run_started + task_timeout if task_timeout > 0 else None
        watchdog = self._watchdog

        def check_active() -> None:
            if self._cancellation.is_set():
                raise OperationCancelled("任务已由用户取消")
            if watchdog and watchdog.stalled:
                raise ToolDeadlineExceeded(f"无进展看门狗已终止当前阶段：{watchdog.reason}")
            if deadline is not None and time.monotonic() >= deadline:
                raise ToolDeadlineExceeded("任务已达到可选后备时间限制 task_timeout_seconds")

        def emit(kind: str, message: str, **details: Any) -> None:
            if watchdog:
                watchdog.heartbeat(kind)
            if on_progress:
                on_progress(ProgressEvent(kind, message, time.monotonic() - run_started, **details))

        self._generation_sink = lambda count: emit("model_progress", f"本地模型流式生成中：{count} 个内容片段")

        def forward_progress(event: ProgressEvent) -> None:
            emit(
                event.kind, event.message, step_id=event.step_id, status=event.status,
                tool_name=event.tool_name, detail=event.detail,
            )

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
        fast_prediction = self._deterministic_fast_path(user_input) if self.config.values["fast_path_enabled"] else None
        self.short_term.add("user", user_input, task_id=task_id)
        emit("task_started", f"任务 {task_id}：接收输入并建立任务")
        try:
            if fast_prediction is None and isinstance(self.model, BaseGenerativeModel):
                self._ensure_model_loaded()
            check_active()
            emit("phase", "阶段 1/8：感知输入与并行认知")
            perception = self.perception.parse(user_input)
            compound_input = len(perception.segments) > 1
            context = self.short_term.context(limit=10)
            thought = self.reasoning.think(
                ReasoningContext(
                    text=user_input, short_term=context, long_term=self.long_term,
                    knowledge=self.knowledge, conversation=self.conversation, task_id=task_id,
                ),
                extra_modules=self.thought_modules.enabled_modules(),
            )
            emit("phase", "并行语义与记忆分析完成")
            check_active()
            if fast_prediction is None and self.semantic_preprocessor and self.config.values["semantic_preprocessing_enabled"] and perception.segments:
                emit("phase", "阶段 2/8：本地模型结合上下文理解语义")
                semantic_analysis = self.semantic_preprocessor.preprocess(
                    user_input, context, self.conversation, thought, task_id, deadline=deadline
                )
                perception = self.perception.parse(semantic_analysis.standalone_input)
                compound_input = compound_input or len(perception.segments) > 1
                emit("phase", "语义预处理完成")
            elif fast_prediction is not None:
                source = "EvoLite 轻量神经路由" if fast_prediction.reasoning.startswith("EvoLite") else "明确指令确定性快速路径"
                emit("phase", f"阶段 2/8：{source}（{fast_prediction.intent}）")
            check_active()
            if fast_prediction is None and self.auto_researcher and self.config.values["network_auto_research"]:
                emit("phase", "阶段 3/8：检查资料缺口与联网研究条件")
                research_result = self.auto_researcher.research(
                    user_input, semantic_analysis, thought, task_id, deadline=deadline
                )
                if research_result.needed:
                    self._integrate_research(thought, research_result)
                    research_records = self._research_records(research_result)
            else:
                emit("phase", "阶段 3/8：本地资料检查完成，无需自动联网研究")
            check_active()
            emit("phase", "阶段 4/8：构建与校验动态任务图")
            media_prediction = self._media_action_prediction(user_input, semantic_analysis)
            if fast_prediction is None and not media_prediction and self._should_use_model_planner(semantic_analysis, compound_input):
                model_plan = self.model_first_planner.plan(
                    user_input, semantic_analysis, thought, self.tools.names(), task_id, deadline=deadline
                )
            if media_prediction:
                predictions = [media_prediction]
            elif model_plan and model_plan.applied and model_plan.mode == "narrative":
                predictions = [ModelResponse("tool:narrative_write", model_plan.confidence, {
                    "prompt": user_input, "scenes": 4,
                }, source_text=user_input, reasoning="模型规划结构化长叙事")]
            elif model_plan and model_plan.applied and model_plan.mode == "creative":
                predictions = [ModelResponse("creative", model_plan.confidence, {
                    "kind": model_plan.creative_kind, "instruction": user_input,
                }, source_text=user_input, reasoning="模型规划创作")]
            elif model_plan and model_plan.applied and model_plan.mode == "cognitive":
                predictions = [ModelResponse("dialogue", model_plan.confidence, source_text=user_input)]
            elif model_plan and model_plan.applied and model_plan.mode == "execute":
                predictions = []
            else:
                predictions = [
                    fast_prediction or self._predict_segment(ModelRequest(
                        text=segment.text, intent_hint=segment.intent_hint,
                        parameters={
                            **segment.parameters, "parallel_reasoning": thought.to_dict(),
                            "available_tools": self.tools.names(),
                        }, context=context,
                    ), semantic_analysis if len(perception.segments) == 1 else None)
                    for segment in perception.segments
                ]
            check_active()
            if len(predictions) == 1 and predictions[0].intent == "creative" and self.cognition:
                emit("phase", "阶段 5/8：本地模型创作与修订")
                creative_result = self.cognition.create(
                    user_input, predictions[0].parameters["kind"], thought, task_id,
                    deadline=deadline, progress=lambda message: emit("tool_progress", message),
                )
                predictions = [ModelResponse(
                    "dialogue", 0.85,
                    {"response": creative_result.text, "supported": True},
                    source_text=user_input, reasoning="EvoMind内置多阶段创作核心",
                )]
            elif len(predictions) == 1 and predictions[0].intent in {"unknown", "dialogue"} and perception.segments:
                if self.cognition:
                    emit("phase", "阶段 5/8：多脑生成、评审与互补融合")
                    ensemble_result = self.cognition.respond(
                        user_input, thought, task_id, deadline=deadline,
                        deliberate=bool(model_plan and model_plan.requires_deliberation),
                    )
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
            if creative_result is None and ensemble_result is None:
                emit("phase", "阶段 5/8：无需额外生成，进入确定性工具执行")
            if model_plan and model_plan.applied and model_plan.mode == "execute":
                plan = model_plan.task_plan
            else:
                if not predictions:
                    predictions = [ModelResponse("unknown", 0.0, source_text=user_input, unsupported_reason="输入为空")]
                plan = self.planner.build(predictions)
            check_active()
            emit("phase", "阶段 6/8：调度工具与执行行为")
            tool_context = ToolContext(
                confirm=self.confirmation_handler, cancellation=self._cancellation,
                metadata={"user_input": user_input, "task_id": task_id}, deadline=deadline,
                watchdog=watchdog,
            )
            self._generation_sink = lambda count: tool_context.notify(f"本地模型流式生成中：{count} 个内容片段")
            result = self.executor.execute(
                plan,
                tool_context,
                task_id,
                user_input,
                on_step,
                forward_progress,
            )
            result.steps = [*research_records, *result.steps]
            self._generation_sink = lambda count: emit("model_progress", f"本地模型流式生成中：{count} 个内容片段")
            if self.config.values["network_fallback_to_local"]:
                self._apply_network_fallback(result, user_input, thought, task_id, deadline=deadline)
            check_active()
            if self._should_evaluate_model_result(result):
                emit("phase", "阶段 7/8：独立状态检查与模型结果复核")
                model_evaluation = self.model_result_evaluator.review(user_input, result, deadline=deadline)
                if model_evaluation and model_evaluation.get("summary") and result.status == TaskStatus.SUCCESS:
                    result.output = self._media_output_text(result, model_evaluation["summary"])
                    if result.metadata.get("network_fallback", {}).get("activated"):
                        result.output = "联网不可用，已自动切换为本地模式。\n" + result.output
            elif not model_evaluation:
                emit("phase", "阶段 7/8：保留确定性检查结果，无需额外模型复核")
            if research_result and research_result.sources and result.status == TaskStatus.SUCCESS:
                sources = "\n".join(
                    f"- {source.get('title') or source.get('url')}：{source.get('url')}"
                    for source in research_result.sources
                )
                result.output += f"\n\n资料来源：\n{sources}"
            check_active()
        except OperationCancelled as exc:
            result = TaskResult(
                task_id, user_input, TaskStatus.CANCELLED, "任务已由用户取消", error=str(exc),
                started_at=task_started_at, finished_at=local_timestamp(),
            )
        except ToolDeadlineExceeded as exc:
            result = TaskResult(
                task_id, user_input, TaskStatus.TIMEOUT, str(exc), error=str(exc),
                started_at=task_started_at, finished_at=local_timestamp(),
            )
        except TimeoutError as exc:
            result = TaskResult(
                task_id, user_input, TaskStatus.TIMEOUT, str(exc), error=str(exc),
                started_at=task_started_at, finished_at=local_timestamp(),
            )
            result.metadata["termination_reason"] = "model_no_progress"
        except KeyboardInterrupt:
            self._cancellation.set()
            result = TaskResult(
                task_id, user_input, TaskStatus.CANCELLED, "任务已被用户中断", error="用户中断",
                started_at=task_started_at, finished_at=local_timestamp(),
            )
        except Exception as exc:
            self.logger.exception("任务 %s 未捕获异常", task_id)
            result = TaskResult(
                task_id, user_input, TaskStatus.FAILED, f"任务失败：{exc}", error=str(exc),
                started_at=task_started_at, finished_at=local_timestamp(),
            )
        result.metadata["reasoning"] = thought.to_dict()
        if watchdog:
            result.metadata["watchdog"] = watchdog.status()
        result.metadata["time_budget_seconds"] = float(self.config.values["task_timeout_seconds"])
        if fast_prediction is not None:
            result.metadata["fast_path"] = {
                "used": True, "backend": "evolite" if fast_prediction.reasoning.startswith("EvoLite") else "deterministic_fallback",
                "reason": fast_prediction.reasoning,
            }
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
        if _allow_reflection and self.config.values["auto_reflection_enabled"] and result.status == TaskStatus.FAILED:
            emit("phase", "失败诊断：分析证据并评估有限安全重试")
            iteration = self.iteration_engine.improve(self, result)
            result.metadata["iteration"] = iteration.to_dict()
            if iteration.improved:
                result.output = "原执行路径失败；经安全策略调整并真实重执行成功：\n" + iteration.metadata.get("retry_output", "")
                result.status = TaskStatus.SUCCESS
                result.error = None
        try:
            self._verify_media_action(result)
        except Exception as exc:
            self.logger.exception("成果验证异常：%s", task_id)
            result.status = TaskStatus.FAILED
            result.error = f"成果验证异常：{exc}"
            result.output = f"任务失败：{result.error}"
        result.started_at = task_started_at
        result.finished_at = local_timestamp()
        self.short_term.add_task(result)
        self._register_artifacts(result)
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
        result.duration_seconds = time.monotonic() - run_started
        result.metadata["duration_seconds"] = result.duration_seconds
        emit("phase", "阶段 8/8：记忆与成果记录完成", status=result.status.value)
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

    def _should_use_model_planner(self, analysis: SemanticAnalysis | None, compound_input: bool = False) -> bool:
        if (
            not analysis or not analysis.applied or analysis.needs_clarification
            or not self.model_first_planner or not self.config.values["model_planning_enabled"]
        ):
            return False
        if compound_input:
            return True
        route = self.semantic_policy.route(analysis, self.tools.names()) if self.semantic_policy else None
        if self.config.values["fast_path_enabled"] and route and analysis.primary_intent != "compound":
            if route.intent in SemanticPolicy.INTENT_TOOLS:
                return False
            if route.intent == "creative" and analysis.confidence >= float(
                self.semantic_preprocessor.rules.get("side_effect_confidence_threshold", 0.82)
            ):
                return False
            if route.intent in {"tool:narrative_write", "tool:audio_book_generate"}:
                return False
        return not route or route.intent != "semantic_dialogue"

    def _register_tool_modules(self) -> None:
        active_names = set(self.tools.names())
        for name in set(self.module_bus.modules) - active_names:
            self.module_bus.unregister(name)
        for tool in self.tools:
            previous = self.module_bus.modules.get(tool.name)
            self.module_bus.register(CognitiveModule(
                name=tool.name, capabilities=[tool.name],
                handler=lambda payload, tool=tool: tool.run(
                    payload.get("arguments", payload),
                    payload.get("context") or ToolContext(
                        confirm=self.confirmation_handler, cancellation=self._cancellation,
                        metadata={"user_input": payload.get("_user_input", "")},
                    ),
                ),
                resource_cost=5.0 if tool.name in {
                    "image_analyze", "video_analyze", "audio_transcribe", "long_text_summary",
                    "narrative_write", "audio_book_generate", "image_generate", "audio_generate", "video_generate",
                } else 1.0,
                enabled=previous.enabled if previous else True,
                success_rate=previous.success_rate if previous else 0.5,
                calls=previous.calls if previous else 0,
                failures=previous.failures if previous else 0,
                total_duration_seconds=previous.total_duration_seconds if previous else 0.0,
                metadata={"description": tool.description, "registry_managed": True},
            ), replace=True)

    def _register_artifacts(self, result: TaskResult) -> None:
        read_only = {"file_read", "document_read", "image_analyze", "video_analyze", "audio_transcribe", "music_analyze", "long_text_summary", "task_history"}
        artifacts = []
        warnings = []
        for step in result.steps:
            if step.tool_name in read_only:
                continue
            for attempt in step.attempts:
                data = attempt.data if isinstance(attempt.data, dict) else {}
                for key in ("path", "metadata_path", "chapters_path"):
                    value = data.get(key)
                    if not isinstance(value, str) or not value:
                        continue
                    path = Path(value)
                    if path.suffix.casefold() not in self.artifacts.MEDIA_SUFFIXES or not path.is_file():
                        continue
                    try:
                        artifacts.append(self.artifacts.register(
                            path, result.task_id, {
                                "source_tool": step.tool_name, "arguments": step.arguments,
                                "source_step_id": step.step_id, "model_architecture": self.model.architecture,
                                "validation_scope": "文件生成与哈希登记；不是语义或媒体质量认证",
                            }))
                    except Exception as exc:
                        warning = f"成果登记失败 {path.name}: {type(exc).__name__}: {exc}"
                        warnings.append(warning)
                        self.logger.warning(warning)
        if artifacts:
            result.metadata["artifacts"] = artifacts
        if warnings:
            result.metadata["artifact_warnings"] = warnings

    @staticmethod
    def _media_output_text(result: TaskResult, fallback: str) -> str:
        if not SemanticPolicy.explicit_media_tool(result.user_input):
            return fallback
        for step in result.steps:
            for attempt in step.attempts:
                if attempt.success and isinstance(attempt.data, dict) and attempt.data.get("formatted"):
                    return str(attempt.data["formatted"])
        return fallback

    def _should_evaluate_model_result(self, result: TaskResult) -> bool:
        if not self.model_result_evaluator or not self.config.values["model_evaluation_enabled"]:
            return False
        if self.config.values["model_evaluation_mode"] == "never":
            return False
        if self.config.values["model_evaluation_mode"] == "always":
            return True
        if len(result.steps) > 1:
            return True
        if result.metadata.get("auto_research"):
            return True
        return not self.config.values["fast_path_enabled"] or not result.steps or result.steps[0].tool_name not in {
            "calculator", "datetime", "memory", "knowledge", "file_read", "file_search", "system_info", "task_history",
        }

    def _deterministic_fast_path(self, text: str) -> ModelResponse | None:
        if self.evolite_router is not None and len(text) <= 256:
            prediction = self.evolite_router.predict(ModelRequest(text=text))
            if prediction.intent != "unknown":
                allowed = self._validate_evolite_route(prediction, text)
                if allowed is not None:
                    return allowed
        prediction = self.rule_router.predict(ModelRequest(text=text))
        if prediction.intent == "help":
            return prediction
        if prediction.intent != "calculate" or len(text) > 200:
            return None
        expression = prediction.parameters.get("expression", "")
        if not re.fullmatch(r"[\d\s()+*/%^.,!:=<>-]+", expression):
            return None
        prediction.reasoning = "严格数学表达式快速路径；由安全计算器验证"
        return prediction

    def _validate_evolite_route(self, prediction: ModelResponse, text: str) -> ModelResponse | None:
        intent = prediction.intent
        if intent in {"datetime", "help", "system_info"}:
            return prediction
        if intent == "creative":
            return prediction if prediction.parameters.get("kind") in {"lyrics", "article"} else None
        if intent in {"remember", "file_write", "dialogue", "unknown"}:
            return None
        parsed = self.rule_router.predict(ModelRequest(text=text))
        if parsed.intent != intent:
            return None
        required = {
            "calculate": "expression", "file_read": "path", "file_search": "pattern",
            "web_search": "query", "web_fetch": "url",
        }.get(intent)
        if required and not parsed.parameters.get(required):
            return None
        if intent == "calculate" and not re.fullmatch(r"[\d\s()+*/%^.,!:=<>-]+", parsed.parameters.get("expression", "")):
            return None
        if intent in {"recall", "knowledge"}:
            if parsed.parameters.get("action") != "search":
                return None
            if intent == "knowledge" and not parsed.parameters.get("query", "").strip():
                return None
        prediction.parameters = parsed.parameters
        return prediction

    def _media_action_prediction(
        self, user_input: str, analysis: SemanticAnalysis | None,
    ) -> ModelResponse | None:
        tool = SemanticPolicy.explicit_media_tool(user_input)
        if not tool or (analysis and analysis.primary_intent == "compound"):
            return None
        policy = self.semantic_policy or SemanticPolicy({})
        if tool not in self.tools.names():
            return ModelResponse(
                "unknown", 0.0, source_text=user_input,
                unsupported_reason=f"{tool} 未启用，不能声称已生成对应媒体文件",
            )
        if analysis and analysis.applied:
            route = policy.route(analysis, self.tools.names())
            if route and route.intent in {tool, f"tool:{tool}"}:
                return route
        arguments = policy._normalize_arguments(tool, tool, {"prompt": user_input}, source_text=user_input)
        return ModelResponse(
            f"tool:{tool}", 0.9, arguments or {"prompt": user_input},
            source_text=user_input, reasoning="明确媒体动作的确定性回退，必须实际执行并验证文件",
        )

    def _verify_media_action(self, result: TaskResult) -> None:
        tool = SemanticPolicy.explicit_media_tool(result.user_input)
        if not tool or result.status != TaskStatus.SUCCESS:
            return
        successful_steps = [
            step for step in result.steps
            if step.tool_name == tool and any(attempt.success for attempt in step.attempts)
        ]
        successful_attempts = [
            (step, attempt) for step in successful_steps for attempt in step.attempts if attempt.success
        ]
        suffixes = {
            "video_generate": {".mp4"}, "image_generate": {".png", ".jpg", ".jpeg"},
            "audio_generate": {".mp3"}, "music_generate": {".mp3"}, "song_generate": {".mp3"},
        }[tool]
        files = []
        for step, attempt in successful_attempts:
            value = attempt.data.get("path") if isinstance(attempt.data, dict) else None
            if not isinstance(value, str):
                continue
            try:
                path = self.path_policy.resolve(value, must_exist=True)
                if not path.is_file() or path.stat().st_size <= 0 or path.suffix.casefold() not in suffixes:
                    continue
                requested = step.arguments.get("path")
                if requested:
                    expected_path = self.path_policy.resolve(requested)
                    if path != expected_path:
                        result.metadata["path_error"] = f"实际输出 {path} 不是用户指定的 {expected_path}"
                        continue
                if tool == "image_generate":
                    from PIL import Image
                    with Image.open(path) as image:
                        expected = (int(step.arguments["width"]), int(step.arguments["height"])) if (
                            "width" in step.arguments and "height" in step.arguments
                        ) else None
                        if expected and image.size != expected:
                            result.metadata["dimension_error"] = f"{path.name}: {image.size} != {expected}"
                            continue
                files.append(str(path))
            except (OSError, ValueError, PermissionError):
                continue
        verified = bool(successful_attempts and files)
        result.metadata["media_verification"] = {
            "tool": tool, "verified": verified, "files": files,
            "scope": "成功工具调用、授权非空文件、指定路径与图像尺寸核验，不是语义或艺术质量认证",
        }
        if not verified:
            reason = result.metadata.get("path_error") or (f"未执行 {tool}" if not successful_attempts else "工具未返回可验证的媒体文件")
            result.status = TaskStatus.FAILED
            result.error = f"媒体动作未验证：{reason}"
            result.output = f"媒体任务未完成：{reason}。文本回答不能替代真实工具和文件。"

    def _predict_segment(
        self, request: ModelRequest, semantic_analysis: SemanticAnalysis | None = None
    ) -> ModelResponse:
        media_prediction = self._media_action_prediction(request.text, semantic_analysis)
        if media_prediction:
            return media_prediction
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
        self, result: TaskResult, user_input: str, thought: Thought, task_id: str,
        deadline: float | None = None,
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
                local_answer = self.cognition.respond(local_input, local_thought, task_id, deadline=deadline).text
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

    def benchmark_context(self) -> dict:
        self._ensure_model_loaded()
        profile = ContextBenchmark(self.model).run([4096, 8192, 16384])
        if self.config.values["auto_apply_context_benchmark"]:
            self.config.values["local_context_size"] = profile["selected_context_size"]
        path = self.config.resolve(self.config.values["context_performance_profile_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.config.values["auto_apply_context_benchmark"] and self.config.source_path:
            self.config.save(self.config.source_path)
        return profile

    def cancel(self) -> None:
        self._cancellation.set()

    def switch_model(self, name: str) -> None:
        with self._model_resource_lock:
            self._switch_model_with_resources(name)

    def _switch_model_with_resources(self, name: str) -> None:
        previous = self.model
        should_reload = previous.status()["state"] == "loaded"
        previous.unload()
        self._restore_media_model_settings()
        try:
            candidate = self.models.create(
                name, load=not self.config.values["lazy_main_model"] or name == "evolite_router"
            )
        except Exception as candidate_error:
            if should_reload:
                try:
                    previous.load()
                except Exception as rollback_error:
                    self.logger.error("恢复原模型失败：%s", rollback_error)
                    raise RuntimeError(f"候选模型加载失败，且恢复原模型失败：{rollback_error}") from candidate_error
            raise
        self.model = candidate
        self._configure_ensemble()
        self._unload_main_if_lazy()
        self.config.values["model_type"] = name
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

    def request_external_help(
        self, goal: str, capability: str = "reasoning", context: str = "", role: str = "hint",
        approved: bool = False, allow_learning: bool = False,
    ) -> dict:
        if not self.external_gateway.adapters:
            return {"status": "unavailable", "message": "未配置外部适配器；核心本地能力仍可独立运行"}
        self._ensure_model_loaded()
        try:
            result = self.external_gateway.request(ExternalRequest(
                goal=goal, capability=capability, context=context, role=role,
                allow_learning=allow_learning,
            ), approved=approved)
        except Exception as exc:
            return {"status": "unavailable", "message": str(exc), "fallback": "local"}
        if allow_learning and result.get("text", "").strip():
            learned = self.learner.propose(
                f"未验证外部建议：{result['text'][:2000]}", source_type="external",
                source_ref=f"external:{result['request_id']}",
            )
            result["learning_candidate"] = learned["candidate"]
        return result

    def learn(self, statement: str) -> dict:
        return self.learner.propose(statement, source_type="user", source_ref="cli")

    def review_learning(self) -> dict:
        return {"verification": self.learner.verify_all(), "reflection": self.learner.reflect()}

    def propose_evolution(self, requirement: str) -> dict:
        if not isinstance(self.model, BaseGenerativeModel):
            raise RuntimeError("当前规则模型不能生成代码提案；请切换到已加载的本地生成模型")
        with self._model_resource_lock:
            self._ensure_model_loaded()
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
            "evolite": self.evolite_router.status() if self.evolite_router else {
                "enabled": self.config.values["evolite_enabled"], "available": False,
            },
            "cognitive_modules": self.module_bus.status(),
            "external_adapters": sorted(self.external_gateway.adapters),
            "cognitive_core": self.cognition.status() if self.cognition else None,
            "semantic_preprocessing": {
                "enabled": self.config.values["semantic_preprocessing_enabled"],
                "model_backed": self.semantic_preprocessor is not None,
                "management_rules": self.semantic_preprocessor.rules if self.semantic_preprocessor else None,
            },
            "tiered_context": self.tiered_context.stats() if self.tiered_context else None,
            "media_hub": self.media_hub.status(),
            "media_coordinator": self.media_coordinator.status(),
            "native_video": {
                "enabled": self.config.values["native_video_enabled"],
                "backend": self.config.values["video_generation_backend"],
                "status": self._native_backend.status() if self._native_backend else None,
            },
            "media_paths": {
                key: str(self.config.resolve(self.config.values[key]))
                for key in ("media_output_directory", "media_data_directory", "media_temp_directory", "media_self_models_directory")
            },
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
        self.media_coordinator.close()
        if self._native_backend is not None:
            self._native_backend.unload()
        self.model.unload()
        self._restore_media_model_settings()
        if self._coder_instance is not None:
            self._coder_instance.unload()
        if self.evolite_router is not None and self.evolite_router is not self.model:
            self.evolite_router.unload()
        self._close_logging()
        self._closed = True

    def __enter__(self) -> LocalAgent:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
