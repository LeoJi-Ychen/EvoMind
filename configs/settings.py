from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "agent_name": "EvoMind",
    "model_type": "rule_based",
    "max_task_steps": 12,
    "max_retries": 1,
    "task_timeout_seconds": 0.0,
    "step_timeout_seconds": 0.0,
    "max_parallel_steps": 3,
    "model_no_progress_timeout_seconds": 120.0,
    "watchdog_stall_seconds": 120.0,
    "watchdog_check_interval_seconds": 1.0,
    "max_cycle_repeats": 2,
    "progress_enabled": True,
    "progress_interval_seconds": 5.0,
    "fast_path_enabled": False,
    "evolite_enabled": False,
    "lazy_main_model": False,
    "evolite_checkpoint_path": "checkpoints/evolite_router.pt",
    "evolite_min_confidence": 0.82,
    "evolite_min_margin": 0.35,
    "brain_fast_mode": False,
    "semantic_cache_enabled": False,
    "auto_reflection_enabled": False,
    "max_reflection_attempts": 1,
    "artifact_database_path": "data/artifacts.db",
    "external_gateway_log_path": "data/external_calls.jsonl",
    "model_evaluation_mode": "complex",
    "short_term_memory_capacity": 30,
    "database_path": "data/agent.db",
    "experience_database_path": "data/experience.db",
    "conversation_database_path": "data/conversation.db",
    "learning_database_path": "data/learning.db",
    "thought_modules_path": "data/thought_modules.json",
    "brain_policy_path": "data/brain_policy.json",
    "evolution_directory": "data/evolution",
    "local_model_path": "checkpoints/model.gguf",
    "hf_model_path": "checkpoints/Qwen2.5-0.5B-Instruct",
    "hf_adapter_path": "",
    "training_model_path": "checkpoints/Qwen2.5-0.5B-Instruct",
    "training_output_directory": "checkpoints/lora_candidates",
    "coder_model_path": "checkpoints/Qwen2.5-Coder-7B-Instruct-GGUF/qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    "code_output_directory": "workspace/code",
    "code_max_files": 12,
    "code_max_chunks_per_file": 12,
    "code_chunk_max_tokens": 1024,
    "code_execute_tests": True,
    "code_validation_no_progress_seconds": 60.0,
    "knowledge_path": "data/knowledge.json",
    "workspace_dir": "workspace",
    "allowed_directories": ["workspace"],
    "tools": {
        "calculator": True,
        "datetime": True,
        "file_read": True,
        "file_write": True,
        "file_search": True,
        "knowledge": True,
        "memory": True,
        "system_info": True,
        "task_history": True,
        "web_search": True,
        "web_fetch": True,
        "web_learn": True,
        "image_analyze": False,
        "video_analyze": False,
        "audio_transcribe": False,
        "long_text_summary": False,
        "narrative_write": False,
        "audio_book_generate": False,
        "image_generate": False,
        "audio_generate": False,
        "code_write": True,
        "document_read": True,
        "document_write": True,
        "music_analyze": True,
        "music_generate": True,
        "song_generate": True,
        "video_generate": False,
    },
    "log_level": "INFO",
    "log_file": "logs/agent.log",
    "debug": False,
    "confirm_file_overwrite": True,
    "confirm_destructive_operations": True,
    "max_file_read_bytes": 1_048_576,
    "max_file_write_bytes": 1_048_576,
    "max_input_length": 10_000,
    "reasoning_max_workers": 5,
    "reasoning_module_timeout_seconds": 0.0,
    "conversation_compress_threshold": 40,
    "conversation_keep_recent": 10,
    "conversation_summary_max_chars": 2000,
    "learning_auto_observe": True,
    "learning_auto_promote": False,
    "learning_review_after_days": 30,
    "network_enabled": False,
    "network_fallback_to_local": True,
    "network_timeout_seconds": 10.0,
    "network_max_bytes": 1_000_000,
    "network_allowed_domains": [],
    "network_allow_http": False,
    "network_allow_private_addresses": False,
    "network_allowed_ports": [80, 443],
    "network_search_url": "https://www.bing.com/search",
    "local_context_size": 8192,
    "media_model_context_size": 4096,
    "media_model_gpu_layers": 16,
    "max_context_size": 40960,
    "max_output_tokens": 2048,
    "tiered_context_enabled": False,
    "tiered_context_database_path": "data/tiered_context.db",
    "context_hot_token_budget": 4096,
    "context_warm_items": 3,
    "context_cold_matches": 4,
    "context_cache_items": 32,
    "context_performance_profile_path": "data/context_performance.json",
    "auto_apply_context_benchmark": False,
    "local_gpu_layers": -1,
    "local_threads": 8,
    "local_max_tokens": 512,
    "brain_max_workers": 3,
    "brain_candidate_max_tokens": 384,
    "creative_max_tokens": 640,
    "brain_timeout_seconds": 0.0,
    "brain_critic_enabled": True,
    "brain_seed": 42,
    "evolution_auto_propose": True,
    "training_max_length": 128,
    "training_learning_rate": 0.0001,
    "training_epochs": 1,
    "training_max_steps": 1,
    "training_lora_rank": 4,
    "training_lora_alpha": 8,
    "training_lora_dropout": 0.0,
    "autonomous_training_enabled": False,
    "autonomous_training_min_samples": 5,
    "autonomous_training_max_steps": 4,
    "autonomous_promotion_enabled": False,
    "autonomous_training_state_path": "data/autonomous_training.json",
    "semantic_preprocessing_enabled": False,
    "management_rules_path": "configs/management_rules.json",
    "model_planning_enabled": False,
    "model_evaluation_enabled": False,
    "model_memory_summary_enabled": False,
    "model_planner_max_steps": 6,
    "network_auto_research": False,
    "network_auto_learn": False,
    "network_auto_max_results": 3,
    "network_auto_fetch_pages": 1,
    "vision_model_path": "checkpoints/Qwen2-VL-2B-Instruct",
    "whisper_model_path": "checkpoints/faster-whisper-small",
    "image_generation_model_path": "checkpoints/stable-diffusion-v1-5",
    "tts_model_path": "checkpoints/vits-melo-tts-zh_en",
    "clap_model_path": "checkpoints/clap-htsat-unfused",
    "music_model_path": "checkpoints/stable-audio-open-small",
    "media_output_directory": "workspace/media",
    "media_data_directory": "data/media",
    "media_temp_directory": "data/tmp",
    "media_self_models_directory": "checkpoints/evomind_media",
    "media_self_models_enabled": False,
    "media_style": "pixel_art",
    "media_pixel_palette": 24,
    "media_pixel_block_size": 4,
    "media_keep_raw_outputs": True,
    "native_video_enabled": False,
    "video_generation_backend": "storyboard",
    "native_model_path": "checkpoints/LTX-Video",
    "native_offload_mode": "sequential",
    "native_num_frames": 9,
    "native_frame_rate": 8,
    "native_inference_steps": 8,
    "native_width": 768,
    "native_height": 448,
    "video_output_fps": 24,
    "video_interpolation_backend": "ffmpeg_mci",
    "native_embeddings_directory": "data/embeddings",
    "native_text_encoder_device": "auto",
    "llama_server_executable": "checkpoints/llama-b12803/llama-server.exe",
    "server_model_path": "checkpoints/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf",
    "candidate_server_model_path": "checkpoints/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf",
    "fallback_server_model_path": "checkpoints/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
    "llama_server_enable_thinking": False,
}


@dataclass(slots=True)
class AgentConfig:
    values: dict[str, Any]
    project_root: Path
    source_path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def load(
        cls, path: str | Path | None = None, project_root: str | Path | None = None
    ) -> AgentConfig:
        source = Path(path).resolve() if path else None
        if project_root is not None:
            root = Path(project_root).resolve()
        elif source is not None:
            root = source.parent.parent if source.parent.name == "configs" else source.parent
        else:
            root = Path.cwd().resolve()
        values = copy.deepcopy(DEFAULT_CONFIG)
        warnings: list[str] = []
        if source is not None:
            try:
                loaded = json.loads(source.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError("配置根节点必须是 JSON 对象")
                cls._merge(values, loaded)
                if "model_no_progress_timeout_seconds" not in loaded and "model_generation_timeout_seconds" in loaded:
                    values["model_no_progress_timeout_seconds"] = loaded["model_generation_timeout_seconds"]
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                warnings.append(f"配置读取失败，已使用默认配置：{exc}")
        config = cls(values=values, project_root=root, source_path=source, warnings=warnings)
        config._validate()
        return config

    @staticmethod
    def _merge(target: dict[str, Any], updates: dict[str, Any]) -> None:
        for key, value in updates.items():
            if key not in target:
                continue
            if isinstance(target[key], dict) and isinstance(value, dict):
                target[key].update(value)
            else:
                target[key] = value

    def _validate(self) -> None:
        positive_ints = {
            "max_task_steps": 12,
            "max_parallel_steps": 3,
            "max_cycle_repeats": 2,
            "short_term_memory_capacity": 30,
            "max_file_read_bytes": 1_048_576,
            "max_file_write_bytes": 1_048_576,
            "max_input_length": 10_000,
            "reasoning_max_workers": 5,
            "conversation_compress_threshold": 40,
            "conversation_keep_recent": 10,
            "conversation_summary_max_chars": 2000,
            "learning_review_after_days": 30,
            "network_max_bytes": 1_000_000,
            "local_context_size": 8192,
            "media_model_context_size": 4096,
            "local_threads": 8,
            "local_max_tokens": 512,
            "brain_max_workers": 3,
            "brain_candidate_max_tokens": 384,
            "creative_max_tokens": 640,
            "brain_seed": 42,
            "training_max_length": 128,
            "training_epochs": 1,
            "training_max_steps": 1,
            "training_lora_rank": 4,
            "training_lora_alpha": 8,
            "autonomous_training_min_samples": 5,
            "autonomous_training_max_steps": 4,
            "model_planner_max_steps": 6,
            "context_hot_token_budget": 4096,
            "context_warm_items": 3,
            "context_cold_matches": 4,
            "context_cache_items": 32,
            "code_max_files": 12, "code_max_chunks_per_file": 12, "code_chunk_max_tokens": 1024,
            "network_auto_max_results": 3,
            "network_auto_fetch_pages": 1,
            "native_num_frames": 9, "native_frame_rate": 8, "native_inference_steps": 8,
            "native_width": 768, "native_height": 448,
        }
        for key, default in positive_ints.items():
            value = self.values.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                self.warnings.append(f"配置项 {key} 无效，已恢复为 {default}")
                self.values[key] = default
        retries = self.values.get("max_retries")
        if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 10:
            self.warnings.append("配置项 max_retries 无效，已恢复为 1")
            self.values["max_retries"] = 1
        timeout = self.values.get("task_timeout_seconds")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout < 0:
            self.warnings.append(f"配置项 task_timeout_seconds 无效，已恢复为 {DEFAULT_CONFIG['task_timeout_seconds']}")
            self.values["task_timeout_seconds"] = DEFAULT_CONFIG["task_timeout_seconds"]
        for key, default in (
            ("reasoning_module_timeout_seconds", 0.0), ("network_timeout_seconds", 10.0),
            ("brain_timeout_seconds", 0.0), ("step_timeout_seconds", 0.0),
            ("model_no_progress_timeout_seconds", 120.0), ("watchdog_stall_seconds", 120.0),
            ("progress_interval_seconds", 5.0),
            ("code_validation_no_progress_seconds", 60.0),
        ):
            value = self.values.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                self.warnings.append(f"配置项 {key} 无效，已恢复为 {default}")
                self.values[key] = default
        if self.values["network_timeout_seconds"] <= 0:
            self.warnings.append("联网无数据超时必须大于 0，已恢复为 10 秒")
            self.values["network_timeout_seconds"] = 10.0
        if self.values["progress_interval_seconds"] <= 0:
            self.warnings.append("进度显示间隔必须大于 0，已恢复为 5 秒")
            self.values["progress_interval_seconds"] = 5.0
        interval = self.values.get("watchdog_check_interval_seconds")
        if isinstance(interval, bool) or not isinstance(interval, (int, float)) or interval <= 0:
            self.warnings.append("看门狗检查间隔无效，已恢复为 1 秒")
            self.values["watchdog_check_interval_seconds"] = 1.0
        if self.values["reasoning_max_workers"] > 32:
            self.warnings.append("并行思考线程数过大，已恢复为 5")
            self.values["reasoning_max_workers"] = 5
        if self.values["brain_max_workers"] > 16:
            self.warnings.append("多脑线程数过大，已恢复为 3")
            self.values["brain_max_workers"] = 3
        if self.values["max_parallel_steps"] > 8:
            self.warnings.append("并行任务步骤数过大，已恢复为 3")
            self.values["max_parallel_steps"] = 3
        attempts = self.values.get("max_reflection_attempts")
        if isinstance(attempts, bool) or not isinstance(attempts, int) or not 0 <= attempts <= 1:
            self.warnings.append("反思重试次数无效，已恢复为 1")
            self.values["max_reflection_attempts"] = 1
        if self.values.get("model_evaluation_mode") not in {"complex", "always", "never"}:
            self.warnings.append("模型复核模式无效，已恢复为 complex")
            self.values["model_evaluation_mode"] = "complex"
        for key in (
            "progress_enabled", "fast_path_enabled", "brain_fast_mode", "semantic_cache_enabled",
            "auto_reflection_enabled", "model_evaluation_enabled", "model_planning_enabled", "evolite_enabled", "lazy_main_model",
            "media_self_models_enabled", "media_keep_raw_outputs", "native_video_enabled", "code_execute_tests",
        ):
            if not isinstance(self.values.get(key), bool):
                self.warnings.append(f"配置项 {key} 必须是布尔值，已恢复默认值")
                self.values[key] = DEFAULT_CONFIG[key]
        for key in ("evolite_min_confidence", "evolite_min_margin"):
            value = self.values.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                self.warnings.append(f"配置项 {key} 无效，已恢复为 {DEFAULT_CONFIG[key]}")
                self.values[key] = DEFAULT_CONFIG[key]
        if self.values.get("media_style") not in {"pixel_art", "natural"}:
            self.warnings.append("媒体风格无效，已恢复为 pixel_art")
            self.values["media_style"] = "pixel_art"
        if isinstance(self.values.get("media_pixel_palette"), bool) or not isinstance(self.values.get("media_pixel_palette"), int) or not 4 <= self.values["media_pixel_palette"] <= 64:
            self.warnings.append("像素风调色板无效，已恢复为 24 色")
            self.values["media_pixel_palette"] = 24
        if isinstance(self.values.get("media_pixel_block_size"), bool) or not isinstance(self.values.get("media_pixel_block_size"), int) or not 1 <= self.values["media_pixel_block_size"] <= 16:
            self.warnings.append("像素块尺寸无效，已恢复为 4")
            self.values["media_pixel_block_size"] = 4
        output_fps = self.values.get("video_output_fps")
        if isinstance(output_fps, bool) or not isinstance(output_fps, int) or not 0 <= output_fps <= 60:
            self.warnings.append("输出帧率无效，已恢复为 24；设为 0 可关闭插帧")
            self.values["video_output_fps"] = 24
        if self.values.get("video_interpolation_backend") not in {"none", "ffmpeg_mci"}:
            self.warnings.append("插帧后端无效，已恢复为 ffmpeg_mci；RIFE 未部署")
            self.values["video_interpolation_backend"] = "ffmpeg_mci"
        if self.values["video_generation_backend"] not in {"storyboard", "native_ltx"}:
            self.warnings.append("视频后端无效，已恢复为 storyboard")
            self.values["video_generation_backend"] = "storyboard"
        if self.values["native_offload_mode"] not in {"model", "sequential", "none"}:
            self.warnings.append("原生视频卸载模式无效，已恢复为 sequential")
            self.values["native_offload_mode"] = "sequential"
        if self.values.get("native_text_encoder_device") not in {"auto", "cpu", "cuda"}:
            self.warnings.append("T5 编码设备无效，已恢复为 auto")
            self.values["native_text_encoder_device"] = "auto"
        if self.values["native_num_frames"] > 257 or (self.values["native_num_frames"] - 1) % 8:
            self.warnings.append("原生视频帧数必须为 8n+1 且不超过 257，已恢复为 9")
            self.values["native_num_frames"] = 9
        if self.values["native_frame_rate"] > 60:
            self.warnings.append("原生视频帧率超出限制，已恢复为 8")
            self.values["native_frame_rate"] = 8
        if self.values["native_inference_steps"] != 8:
            self.warnings.append("LTX 0.9.8 蒸馏后端要求 8 步采样，已恢复为 8")
            self.values["native_inference_steps"] = 8
        for key in ("native_width", "native_height"):
            if self.values[key] % 32 or not 256 <= self.values[key] <= 768:
                self.warnings.append(f"{key} 必须为 32 的倍数且位于 256 到 768，已恢复默认值")
                self.values[key] = DEFAULT_CONFIG[key]
        learning_rate = self.values.get("training_learning_rate")
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not 0 < learning_rate <= 1:
            self.warnings.append("训练学习率无效，已恢复为 0.0001")
            self.values["training_learning_rate"] = 0.0001
        dropout = self.values.get("training_lora_dropout")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
            self.warnings.append("LoRA dropout 无效，已恢复为 0")
            self.values["training_lora_dropout"] = 0.0
        gpu_layers = self.values.get("local_gpu_layers")
        if isinstance(gpu_layers, bool) or not isinstance(gpu_layers, int) or not -1 <= gpu_layers <= 10_000:
            self.warnings.append("GPU 层数配置无效，已恢复为 -1（由后端尝试全部卸载）")
            self.values["local_gpu_layers"] = -1
        media_gpu_layers = self.values.get("media_model_gpu_layers")
        if isinstance(media_gpu_layers, bool) or not isinstance(media_gpu_layers, int) or not -1 <= media_gpu_layers <= 10_000:
            self.warnings.append("媒体模型 GPU 层数无效，已恢复为 16")
            self.values["media_model_gpu_layers"] = 16
        if self.values["media_model_context_size"] > self.values["local_context_size"]:
            self.warnings.append("媒体上下文不能大于主模型上下文，已按主模型上下文限制")
            self.values["media_model_context_size"] = self.values["local_context_size"]
        native_limit = self.values.get("max_context_size", 40960)
        if isinstance(native_limit, bool) or not isinstance(native_limit, int) or native_limit <= 0:
            self.warnings.append("最大上下文配置无效，已恢复为 40960")
            native_limit = 40960
            self.values["max_context_size"] = native_limit
        if self.values["local_context_size"] > native_limit:
            self.warnings.append(f"上下文超过模型元数据上限，已限制为 {native_limit}")
            self.values["local_context_size"] = native_limit
        max_output = self.values.get("max_output_tokens", 2048)
        if isinstance(max_output, bool) or not isinstance(max_output, int) or max_output <= 0:
            max_output = 2048
            self.values["max_output_tokens"] = max_output
        output_limit = min(max_output, max(1, self.values["local_context_size"] // 2))
        if self.values["local_max_tokens"] > output_limit:
            self.warnings.append(f"输出 token 超过安全预留，已限制为 {output_limit}")
            self.values["local_max_tokens"] = output_limit
        domains = self.values.get("network_allowed_domains")
        if not isinstance(domains, list) or not all(isinstance(domain, str) for domain in domains):
            self.warnings.append("联网域名白名单无效，已恢复为空列表")
            self.values["network_allowed_domains"] = []
        if not isinstance(self.values.get("network_search_url"), str) or not self.values["network_search_url"].startswith(("https://", "http://")):
            self.warnings.append("联网检索入口无效，已恢复默认值")
            self.values["network_search_url"] = DEFAULT_CONFIG["network_search_url"]
        ports = self.values.get("network_allowed_ports")
        if not isinstance(ports, list) or not ports or not all(isinstance(port, int) and 1 <= port <= 65535 for port in ports):
            self.warnings.append("联网端口配置无效，已恢复为 80/443")
            self.values["network_allowed_ports"] = [80, 443]
        if not isinstance(self.values.get("tools"), dict):
            self.warnings.append("工具配置无效，已启用默认工具")
            self.values["tools"] = copy.deepcopy(DEFAULT_CONFIG["tools"])
        for key in (
            "agent_name", "model_type", "database_path", "experience_database_path",
            "conversation_database_path", "learning_database_path", "thought_modules_path",
            "brain_policy_path", "evolution_directory", "local_model_path", "hf_model_path",
            "evolite_checkpoint_path",
            "training_model_path", "training_output_directory", "knowledge_path", "coder_model_path", "code_output_directory",
            "vision_model_path", "whisper_model_path", "image_generation_model_path", "tts_model_path",
            "clap_model_path", "music_model_path",
            "media_output_directory", "media_data_directory", "media_temp_directory", "media_self_models_directory",
            "native_model_path", "native_offload_mode", "video_generation_backend", "native_embeddings_directory",
            "tiered_context_database_path", "context_performance_profile_path",
            "llama_server_executable", "server_model_path", "candidate_server_model_path", "fallback_server_model_path",
            "management_rules_path",
            "artifact_database_path", "external_gateway_log_path",
        ):
            if not isinstance(self.values.get(key), str) or not self.values[key].strip():
                self.warnings.append(f"配置项 {key} 无效，已恢复默认值")
                self.values[key] = DEFAULT_CONFIG[key]
        directories = self.values.get("allowed_directories")
        if not isinstance(directories, list) or not directories or not all(
            isinstance(item, str) and item.strip() for item in directories
        ):
            self.warnings.append("允许访问目录配置无效，已限制为 workspace")
            self.values["allowed_directories"] = ["workspace"]
        for key in ("media_output_directory", "media_data_directory", "media_temp_directory", "media_self_models_directory", "native_embeddings_directory", "native_model_path", "code_output_directory", "coder_model_path", "clap_model_path", "music_model_path"):
            try:
                self.resolve(self.values[key]).relative_to(self.project_root)
            except ValueError:
                self.warnings.append(f"{key} 必须位于项目目录内，已恢复为 {DEFAULT_CONFIG[key]}")
                self.values[key] = DEFAULT_CONFIG[key]
        level = str(self.values.get("log_level", "INFO")).upper()
        self.values["log_level"] = level if level in {"DEBUG", "INFO", "WARNING", "ERROR"} else "INFO"
        self.values["debug"] = bool(self.values.get("debug", False))

    def resolve(self, configured_path: str | Path) -> Path:
        path = Path(configured_path)
        return path.resolve() if path.is_absolute() else (self.project_root / path).resolve()

    @property
    def database_path(self) -> Path:
        return self.resolve(self.values["database_path"])

    @property
    def experience_database_path(self) -> Path:
        return self.resolve(self.values["experience_database_path"])

    @property
    def conversation_database_path(self) -> Path:
        return self.resolve(self.values["conversation_database_path"])

    @property
    def learning_database_path(self) -> Path:
        return self.resolve(self.values["learning_database_path"])

    @property
    def thought_modules_path(self) -> Path:
        return self.resolve(self.values["thought_modules_path"])

    @property
    def brain_policy_path(self) -> Path:
        return self.resolve(self.values["brain_policy_path"])

    @property
    def evolution_directory(self) -> Path:
        return self.resolve(self.values["evolution_directory"])

    @property
    def local_model_path(self) -> Path:
        return self.resolve(self.values["local_model_path"])

    @property
    def hf_model_path(self) -> Path:
        return self.resolve(self.values["hf_model_path"])

    @property
    def hf_adapter_path(self) -> Path | None:
        value = self.values.get("hf_adapter_path", "")
        return self.resolve(value) if isinstance(value, str) and value.strip() else None

    @property
    def training_model_path(self) -> Path:
        return self.resolve(self.values["training_model_path"])

    @property
    def training_output_directory(self) -> Path:
        return self.resolve(self.values["training_output_directory"])

    @property
    def knowledge_path(self) -> Path:
        return self.resolve(self.values["knowledge_path"])

    @property
    def workspace_dir(self) -> Path:
        return self.resolve(self.values["workspace_dir"])

    @property
    def allowed_directories(self) -> list[Path]:
        return [self.resolve(item) for item in self.values["allowed_directories"]]

    @property
    def log_file(self) -> Path:
        return self.resolve(self.values["log_file"])

    def tool_enabled(self, name: str) -> bool:
        return bool(self.values["tools"].get(name, False))

    def ensure_directories(self) -> None:
        for path in (
            self.database_path.parent,
            self.experience_database_path.parent,
            self.conversation_database_path.parent,
            self.learning_database_path.parent,
            self.thought_modules_path.parent,
            self.brain_policy_path.parent,
            self.evolution_directory,
            self.local_model_path.parent,
            self.hf_model_path.parent,
            self.resolve(self.values["tiered_context_database_path"]).parent,
            self.resolve(self.values["context_performance_profile_path"]).parent,
            self.training_model_path.parent,
            self.training_output_directory,
            self.knowledge_path.parent,
            self.workspace_dir,
            self.log_file.parent,
            self.project_root / "checkpoints",
            self.resolve(self.values["media_output_directory"]),
            self.resolve(self.values["code_output_directory"]),
            self.resolve(self.values["media_data_directory"]),
            self.resolve(self.values["media_temp_directory"]),
            self.resolve(self.values["media_self_models_directory"]),
            self.resolve(self.values["native_embeddings_directory"]),
            self.project_root / "data" / "hf_home" / "hub",
            *self.allowed_directories,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.values, ensure_ascii=False, indent=2), encoding="utf-8"
        )
