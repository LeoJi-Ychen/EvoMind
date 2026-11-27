from __future__ import annotations

import json
import re
import socket
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models.base import ModelRequest, ModelResponse, ModelState
from models.generative import BaseGenerativeModel, GenerationRequest, GenerationResponse
from models.router import structured_local_prediction


@dataclass(slots=True)
class LlamaServerSettings:
    executable_path: Path
    model_path: Path
    context_size: int = 4096
    gpu_layers: int = -1
    threads: int = 8
    startup_timeout: float = 90.0
    request_timeout: float = 240.0
    log_file: Path | None = None
    enable_thinking: bool = False


class LocalLlamaServerModel(BaseGenerativeModel):
    architecture = "local_llama_server"
    description = "仅绑定127.0.0.1的新版本 llama.cpp 本地推理进程"
    is_trained_language_model = True

    def __init__(self, settings: LlamaServerSettings) -> None:
        super().__init__()
        self.settings = settings
        self._process: subprocess.Popen | None = None
        self._port: int | None = None
        self._log_handle: Any = None
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def initialize(self) -> None:
        if not self.settings.executable_path.is_file():
            self._state = ModelState.ERROR
            raise FileNotFoundError(f"llama-server 不存在：{self.settings.executable_path}")
        if not self.settings.model_path.is_file():
            self._state = ModelState.ERROR
            raise FileNotFoundError(f"本地模型权重不存在：{self.settings.model_path}")
        self._state = ModelState.READY

    def load(self, checkpoint: str | Path | None = None) -> None:
        if checkpoint is not None:
            self.settings.model_path = Path(checkpoint).resolve()
        if self._state == ModelState.UNINITIALIZED:
            self.initialize()
        self._port = self._free_port()
        log_path = self.settings.log_file or self.settings.model_path.parent / "llama_server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = log_path.open("a", encoding="utf-8")
        command = [
            str(self.settings.executable_path), "-m", str(self.settings.model_path),
            "--host", "127.0.0.1", "--port", str(self._port),
            "-c", str(self.settings.context_size), "-ngl", str(self.settings.gpu_layers),
            "-t", str(self.settings.threads),
        ]
        self._process = subprocess.Popen(
            command, stdout=self._log_handle, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + self.settings.startup_timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(f"llama-server 启动失败，退出码 {self._process.returncode}：{self._log_tail(log_path)}")
            try:
                with self._opener.open(f"http://127.0.0.1:{self._port}/health", timeout=2) as response:
                    if response.status == 200:
                        self._checkpoint = self.settings.model_path.resolve()
                        self._state = ModelState.LOADED
                        return
            except Exception:
                time.sleep(0.5)
        self.unload()
        raise TimeoutError(f"llama-server 启动超时：{self._log_tail(log_path)}")

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self._state != ModelState.LOADED or not self._port:
            raise RuntimeError("本地 llama-server 尚未加载")
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})
        payload = {
            "model": "local", "messages": messages, "max_tokens": request.max_tokens,
            "temperature": request.temperature, "top_p": request.top_p,
            "seed": request.seed, "stop": request.stop,
            "chat_template_kwargs": {"enable_thinking": self.settings.enable_thinking},
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        http_request = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with self._opener.open(http_request, timeout=self.settings.request_timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        choice = result["choices"][0]
        text = choice.get("message", {}).get("content") or choice.get("text") or ""
        if not text.strip() and choice.get("finish_reason") == "length":
            raise RuntimeError("模型思考超出输出上限，未产生最终回答；请增大 max_tokens 或关闭思考模式")
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        usage = result.get("usage", {})
        return GenerationResponse(
            text, self.architecture, choice.get("finish_reason", "unknown"),
            usage.get("prompt_tokens"), usage.get("completion_tokens"),
            {"backend": "llama_server_loopback", "local_only": True, "port": self._port},
        )

    def predict(self, request: ModelRequest) -> ModelResponse:
        return structured_local_prediction(self, request, 512, 42)

    def unload(self) -> None:
        process = self._process
        self._process = None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None
        self._port = None
        super().unload()

    def status(self) -> dict[str, Any]:
        status = super().status()
        status.update({
            "backend": "llama_server_loopback", "port": self._port,
            "pid": self._process.pid if self._process else None,
            "local_only": True, "context_size": self.settings.context_size,
        })
        return status

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    @staticmethod
    def _log_tail(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8", errors="replace")[-2000:]
        except OSError:
            return "无日志"
