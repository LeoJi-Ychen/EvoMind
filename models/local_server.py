from __future__ import annotations

import http.client
import importlib.util
import itertools
import json
import os
import re
import socket
import subprocess
import time
import urllib.error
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
    startup_timeout: float = 0.0
    request_timeout: float = 240.0
    log_file: Path | None = None
    enable_thinking: bool = False
    parallel_slots: int = 1
    max_tokens: int = 512
    cuda_library_paths: tuple[Path, ...] = ()
    auto_detect_cuda_libraries: bool = True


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
        self._log_offset = 0
        self._device_info = "尚未检测"
        self._cpu_fallback_after_oom = False
        self._gpu_fallback_layers_after_oom = 0

    def initialize(self) -> None:
        if not self.settings.executable_path.is_file():
            self._state = ModelState.ERROR
            raise FileNotFoundError(f"llama-server 不存在：{self.settings.executable_path}")
        if not self.settings.model_path.is_file():
            self._state = ModelState.ERROR
            raise FileNotFoundError(f"本地模型权重不存在：{self.settings.model_path}")
        self._state = ModelState.READY

    def load(self, checkpoint: str | Path | None = None) -> None:
        if checkpoint is not None and Path(checkpoint).resolve() != self.settings.model_path:
            self._cpu_fallback_after_oom = False
            self._gpu_fallback_layers_after_oom = 0
        for _ in range(6):
            try:
                self._load_backend(checkpoint)
                return
            except RuntimeError as exc:
                detail = str(exc).casefold()
                if not any(token in detail for token in ("out of memory", "cudamalloc failed", "failed to allocate", "bad allocation", "cuda error")):
                    raise
                if not self._reduce_gpu_layers_for_oom():
                    raise

    def _reduce_gpu_layers_for_oom(self) -> bool:
        current = self.settings.gpu_layers
        if current == 0:
            return False
        reduced = 16 if current < 0 else current // 2 if current > 4 else 0
        self.settings.gpu_layers = reduced
        self._gpu_fallback_layers_after_oom = reduced
        self._cpu_fallback_after_oom = reduced == 0
        if reduced:
            self._device_info += f"；CUDA 显存不足，GPU 层数降为 {reduced}，其余保留 CPU"
        else:
            self._device_info += "；CUDA 显存不足，已明确回退 CPU 加载"
        return True

    def _load_backend(self, checkpoint: str | Path | None = None) -> None:
        if checkpoint is not None:
            checkpoint_path = Path(checkpoint).resolve()
            if checkpoint_path != self.settings.model_path:
                self.unload()
            self.settings.model_path = checkpoint_path
        if self._state == ModelState.LOADED and self._process and self._process.poll() is None and self._port:
            return
        if self._process is not None or self._log_handle is not None:
            self.unload()
        if self._state == ModelState.UNINITIALIZED:
            self.initialize()
        self._port = self._free_port()
        log_path = self._server_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_offset = log_path.stat().st_size if log_path.exists() else 0
        self._log_handle = log_path.open("a", encoding="utf-8")
        environment = self._subprocess_environment()
        self._device_info = self._detect_devices(environment)
        if self.settings.gpu_layers == -1:
            free_mib = self._free_cuda_memory_mib()
            if free_mib is not None and free_mib < 6 * 1024:
                self.settings.gpu_layers = 16
        gpu_layers = "auto" if self.settings.gpu_layers == -1 else str(self.settings.gpu_layers)
        command = [
            str(self.settings.executable_path), "-m", str(self.settings.model_path),
            "--host", "127.0.0.1", "--port", str(self._port),
            "-c", str(self.settings.context_size), "-ngl", gpu_layers,
            "-t", str(self.settings.threads), "--parallel", str(self.settings.parallel_slots),
        ]
        self._process = subprocess.Popen(
            command, stdout=self._log_handle, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env=environment,
        )
        deadline = time.monotonic() + self.settings.startup_timeout if self.settings.startup_timeout > 0 else None
        while deadline is None or time.monotonic() < deadline:
            if self._process.poll() is not None:
                return_code = self._process.returncode
                detail = self._log_tail(log_path)
                self.unload()
                raise RuntimeError(f"llama-server 启动失败，退出码 {return_code}：{detail}")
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

    supports_streaming = True

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self._state != ModelState.LOADED or not self._port:
            self.load()
        if self._process is not None and self._process.poll() is not None:
            self.unload()
            self.load()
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
            "stream": True, "stream_options": {"include_usage": True},
        }
        response_format = request.metadata.get("response_format")
        if response_format is not None:
            if not isinstance(response_format, dict) or response_format.get("type") not in {"json_object", "json_schema"}:
                raise ValueError("本地模型 response_format 必须是受支持的 JSON 格式对象")
            payload["response_format"] = response_format
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        http_request = urllib.request.Request(
            f"http://127.0.0.1:{self._port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"}, method="POST",
        )
        timeout = self.settings.request_timeout if self.settings.request_timeout > 0 else None
        deadline = request.metadata.get("deadline")
        if isinstance(deadline, (int, float)) and not isinstance(deadline, bool):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("本地模型请求已超过后备时间限制")
            timeout = min(timeout, remaining) if timeout is not None else remaining
        observer = request.metadata.get("progress_callback") or self._generation_observer
        chunks: list[str] = []
        usage: dict[str, Any] = {}
        finish_reason = "unknown"
        progress_count = 0

        def notify() -> None:
            nonlocal progress_count
            progress_count += 1
            if observer:
                observer(progress_count)

        try:
            with self._opener.open(http_request, timeout=timeout) as response:
                first_line = response.readline()
                if first_line.lstrip().startswith(b"{"):
                    result = json.loads((first_line + response.read()).decode("utf-8"))
                    choice = result["choices"][0]
                    text = choice.get("message", {}).get("content") or choice.get("text") or ""
                    finish_reason = choice.get("finish_reason", "unknown")
                    usage = result.get("usage", {})
                    if text:
                        notify()
                    return self._response(text, finish_reason, usage, progress_count, False)
                for raw_line in itertools.chain((first_line,), response):
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    usage = event.get("usage", usage)
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta", {})
                    text_part = delta.get("content") or choice.get("text") or ""
                    if text_part:
                        chunks.append(text_part)
                        notify()
                    elif delta.get("reasoning_content"):
                        notify()
        except TimeoutError as exc:
            raise TimeoutError("本地模型流式请求没有可观察进展或连接已超时") from exc
        except (urllib.error.URLError, http.client.IncompleteRead, ConnectionError, json.JSONDecodeError) as exc:
            self._handle_backend_error(exc)
        return self._response("".join(chunks), finish_reason, usage, progress_count, True)

    def _handle_backend_error(self, error: Exception) -> None:
        return_code = self._process.poll() if self._process else None
        log_path = self._server_log_path()
        detail = self._log_tail(log_path)
        message = f"本地推理连接中断（{type(error).__name__}: {error}；进程状态 {return_code}）：{detail}"
        lowered = detail.casefold()
        oom = any(token in lowered for token in ("out of memory", "bad allocation", "cuda error", "cudamalloc failed", "failed to allocate"))
        if oom and self._reduce_gpu_layers_for_oom():
            self.unload()
            try:
                self.load()
                message += f"；已按 GPU 层数 {self.settings.gpu_layers} 重启本地推理，可重试"
            except Exception as recovery_error:
                message += f"；降级重启失败：{recovery_error}"
        else:
            self.unload()
        raise RuntimeError(message) from error

    def _response(
        self, text: str, finish_reason: str, usage: dict[str, Any], progress_count: int, streaming: bool
    ) -> GenerationResponse:
        if not text.strip() and finish_reason == "length":
            raise RuntimeError("模型思考超出输出上限，未产生最终回答；请增大 max_tokens 或关闭思考模式")
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return GenerationResponse(
            text, self.architecture, finish_reason,
            usage.get("prompt_tokens"), usage.get("completion_tokens"),
            {
                "backend": "llama_server_loopback", "local_only": True, "port": self._port,
                "streaming": streaming, "progress_chunks": progress_count,
            },
        )

    def predict(self, request: ModelRequest) -> ModelResponse:
        return structured_local_prediction(self, request, self.settings.max_tokens, 42)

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
            "parallel_slots": self.settings.parallel_slots, "max_tokens": self.settings.max_tokens,
            "device_info": self._device_info, "model_path": str(self.settings.model_path),
            "cpu_fallback_after_oom": self._cpu_fallback_after_oom,
            "gpu_fallback_layers_after_oom": self._gpu_fallback_layers_after_oom,
            "cuda_library_paths": [str(path) for path in self._cuda_library_paths()],
        })
        return status

    def _cuda_library_paths(self) -> list[Path]:
        if os.name != "nt":
            return []
        paths = [Path(path).resolve() for path in self.settings.cuda_library_paths]
        if self.settings.auto_detect_cuda_libraries:
            try:
                spec = importlib.util.find_spec("torch")
                if spec and spec.origin:
                    library = Path(spec.origin).parent / "lib"
                    if library.is_dir():
                        paths.append(library.resolve())
            except (ImportError, OSError):
                pass
            cuda_home = os.environ.get("CUDA_PATH")
            if cuda_home:
                paths.append((Path(cuda_home) / "bin").resolve())
        return list(dict.fromkeys(path for path in paths if path.is_dir()))

    def _subprocess_environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        libraries = self._cuda_library_paths()
        if libraries:
            environment["PATH"] = os.pathsep.join([
                *(str(path) for path in libraries), environment.get("PATH", ""),
            ])
        return environment

    def _detect_devices(self, environment: dict[str, str]) -> str:
        try:
            result = subprocess.run(
                [str(self.settings.executable_path), "--list-devices"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=10, env=environment, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            output = (result.stdout + result.stderr).strip()
            return output[-1200:] if result.returncode == 0 and output else f"设备检测失败：退出码 {result.returncode}"
        except (OSError, subprocess.SubprocessError) as exc:
            return f"设备检测不可用：{exc}"

    def _server_log_path(self) -> Path:
        return self.settings.log_file or self.settings.model_path.parent / f"llama_server_{os.getpid()}.log"

    @staticmethod
    def _free_cuda_memory_mib() -> int | None:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=3, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode == 0:
                return int(result.stdout.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
        return None

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    def _log_tail(self, path: Path) -> str:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                handle.seek(self._log_offset)
                return handle.read()[-2000:]
        except OSError:
            return "无日志"
