from __future__ import annotations

import gc
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models.base import ModelRequest, ModelResponse, ModelState
from models.generative import BaseGenerativeModel, GenerationRequest, GenerationResponse


@dataclass(slots=True)
class GGUFSettings:
    model_path: Path
    context_size: int = 4096
    gpu_layers: int = -1
    threads: int = 8
    seed: int = 42
    max_tokens: int = 512


class LocalGGUFModel(BaseGenerativeModel):
    architecture = "local_gguf"
    description = "通过 llama-cpp-python 直接加载本地 GGUF 权重，不调用在线 API"
    is_trained_language_model = True

    def __init__(self, settings: GGUFSettings) -> None:
        super().__init__()
        self.settings = settings
        self._llm: Any = None
        self._inference_lock = threading.Lock()
        self._dll_directory_handle: Any = None

    def initialize(self) -> None:
        if not self.settings.model_path.is_file():
            self._state = ModelState.ERROR
            raise FileNotFoundError(
                f"本地 GGUF 权重不存在：{self.settings.model_path}。请手动提供权重，系统不会自动下载。"
            )
        if os.name == "nt":
            try:
                import torch
                cuda_libraries = Path(torch.__file__).parent / "lib"
                if cuda_libraries.is_dir():
                    self._dll_directory_handle = os.add_dll_directory(str(cuda_libraries))
            except (ImportError, OSError):
                pass
        try:
            import llama_cpp  # noqa: F401
        except ImportError as exc:
            self._state = ModelState.ERROR
            raise RuntimeError(
                "本地 GGUF 后端缺少 llama-cpp-python；请先离线安装与该机器匹配的 wheel"
            ) from exc
        self._state = ModelState.READY

    def load(self, checkpoint: str | Path | None = None) -> None:
        if checkpoint is not None:
            self.settings.model_path = Path(checkpoint).resolve()
        if self._state == ModelState.UNINITIALIZED:
            self.initialize()
        try:
            from llama_cpp import Llama
            self._llm = Llama(
                model_path=str(self.settings.model_path), n_ctx=self.settings.context_size,
                n_gpu_layers=self.settings.gpu_layers, n_threads=self.settings.threads,
                seed=self.settings.seed, verbose=False,
            )
            self._checkpoint = self.settings.model_path.resolve()
            self._state = ModelState.LOADED
        except Exception:
            self._state = ModelState.ERROR
            raise

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self._state != ModelState.LOADED or self._llm is None:
            raise RuntimeError("本地 GGUF 模型尚未加载")
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})
        with self._inference_lock:
            response = self._llm.create_chat_completion(
                messages=messages,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                seed=request.seed,
                stop=request.stop or None,
                response_format=request.metadata.get("response_format"),
            )
        choice = response["choices"][0]
        text = choice.get("message", {}).get("content") or choice.get("text") or ""
        usage = response.get("usage", {})
        return GenerationResponse(
            text=text.strip(), model=self.architecture,
            finish_reason=choice.get("finish_reason", "unknown"),
            prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
            metadata={"backend": "llama_cpp", "local_only": True},
        )

    def predict(self, request: ModelRequest) -> ModelResponse:
        tools = request.parameters.get("available_tools", [])
        prompt = (
            f"用户输入：{request.text}\n"
            f"可用工具：{', '.join(tools)}\n"
            "如果需要工具，intent 必须是 tool:工具名，tool_arguments 是参数对象。"
            "普通对话用 dialogue；无法确定用 unknown。只输出一个 JSON 对象，不要 Markdown。"
        )
        generated = self.generate(GenerationRequest(
            prompt=prompt,
            system_prompt=(
                "你是EvoMind的本地任务路由器。你只能声明工具调用，不能声称工具已经执行。"
                "输出 schema：{\"intent\":\"dialogue|unknown|tool:name\","
                "\"response\":\"对话文本\",\"tool_arguments\":{},\"confidence\":0.0}。"
            ),
            max_tokens=min(self.settings.max_tokens, 384), temperature=0.1, seed=self.settings.seed,
        ))
        try:
            payload = self._extract_json(generated.text)
            intent = str(payload.get("intent", "unknown"))
            if intent != "dialogue" and intent != "unknown" and not intent.startswith("tool:"):
                raise ValueError("无效 intent")
            confidence = max(0.0, min(float(payload.get("confidence", 0.5)), 1.0))
            parameters = payload.get("tool_arguments", {})
            if not isinstance(parameters, dict):
                raise ValueError("tool_arguments 必须是对象")
            if intent == "dialogue":
                parameters = {"response": str(payload.get("response", "")), "supported": True}
            return ModelResponse(
                intent=intent, confidence=confidence, parameters=parameters,
                source_text=request.text, reasoning="本地 GGUF 结构化预测",
                unsupported_reason=str(payload.get("response", "")) if intent == "unknown" else None,
            )
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return ModelResponse(
                "unknown", 0.0, source_text=request.text,
                reasoning="本地模型未产生有效结构化路由",
                unsupported_reason=f"结构化输出解析失败：{exc}",
            )

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        start = text.find("{")
        if start < 0:
            raise ValueError("输出中没有 JSON 对象")
        payload, _ = json.JSONDecoder().raw_decode(text[start:])
        if not isinstance(payload, dict):
            raise ValueError("模型输出必须是 JSON 对象")
        return payload

    def unload(self) -> None:
        self._llm = None
        gc.collect()
        super().unload()

    def status(self) -> dict[str, Any]:
        status = super().status()
        status.update({
            "backend": "llama_cpp", "context_size": self.settings.context_size,
            "gpu_layers": self.settings.gpu_layers, "threads": self.settings.threads,
            "local_only": True,
        })
        return status
