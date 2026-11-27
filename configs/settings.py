from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "agent_name": "奇点",
    "model_type": "rule_based",
    "max_task_steps": 12,
    "max_retries": 1,
    "task_timeout_seconds": 30.0,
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
    "reasoning_module_timeout_seconds": 3.0,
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
    "local_context_size": 4096,
    "local_gpu_layers": -1,
    "local_threads": 8,
    "local_max_tokens": 512,
    "brain_max_workers": 3,
    "brain_candidate_max_tokens": 384,
    "creative_max_tokens": 640,
    "brain_timeout_seconds": 180.0,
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
    "llama_server_executable": "checkpoints/llama-b12803/llama-server.exe",
    "server_model_path": "checkpoints/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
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
            "local_context_size": 4096,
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
            "network_auto_max_results": 3,
            "network_auto_fetch_pages": 1,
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
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            self.warnings.append("配置项 task_timeout_seconds 无效，已恢复为 30")
            self.values["task_timeout_seconds"] = 30.0
        for key, default in (
            ("reasoning_module_timeout_seconds", 3.0), ("network_timeout_seconds", 10.0),
            ("brain_timeout_seconds", 180.0),
        ):
            value = self.values.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                self.warnings.append(f"配置项 {key} 无效，已恢复为 {default}")
                self.values[key] = default
        if self.values["reasoning_max_workers"] > 32:
            self.warnings.append("并行思考线程数过大，已恢复为 5")
            self.values["reasoning_max_workers"] = 5
        if self.values["brain_max_workers"] > 16:
            self.warnings.append("多脑线程数过大，已恢复为 3")
            self.values["brain_max_workers"] = 3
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
            "training_model_path", "training_output_directory", "knowledge_path",
            "vision_model_path", "whisper_model_path", "image_generation_model_path", "tts_model_path",
            "llama_server_executable", "server_model_path",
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
            self.training_model_path.parent,
            self.training_output_directory,
            self.knowledge_path.parent,
            self.workspace_dir,
            self.log_file.parent,
            self.project_root / "checkpoints",
            *self.allowed_directories,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.values, ensure_ascii=False, indent=2), encoding="utf-8"
        )
