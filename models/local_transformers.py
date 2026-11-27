from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models.base import ModelRequest, ModelResponse, ModelState
from models.generative import BaseGenerativeModel, GenerationRequest, GenerationResponse
from models.router import structured_local_prediction


@dataclass(slots=True)
class HFSettings:
    model_path: Path
    adapter_path: Path | None = None
    max_tokens: int = 512
    seed: int = 42


class LocalTransformersModel(BaseGenerativeModel):
    architecture = "local_transformers"
    description = "本地 Transformers 权重与可选 LoRA 适配器推理，全程 local_files_only"
    is_trained_language_model = True

    def __init__(self, settings: HFSettings) -> None:
        super().__init__()
        self.settings = settings
        self._model: Any = None
        self._tokenizer: Any = None
        self._device = "cpu"
        self._inference_lock = threading.Lock()

    def initialize(self) -> None:
        if not self.settings.model_path.is_dir() or not (self.settings.model_path / "config.json").is_file():
            self._state = ModelState.ERROR
            raise FileNotFoundError(f"本地 Transformers 模型目录或 config.json 不存在：{self.settings.model_path}")
        if self.settings.adapter_path and not (self.settings.adapter_path / "adapter_config.json").is_file():
            self._state = ModelState.ERROR
            raise FileNotFoundError(f"LoRA 适配器不存在：{self.settings.adapter_path}")
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            if self.settings.adapter_path:
                import peft  # noqa: F401
        except ImportError as exc:
            self._state = ModelState.ERROR
            raise RuntimeError("缺少本地 Transformers/PEFT 推理依赖") from exc
        self._state = ModelState.READY

    def load(self, checkpoint: str | Path | None = None) -> None:
        if checkpoint is not None:
            self.settings.model_path = Path(checkpoint).resolve()
        if self._state == ModelState.UNINITIALIZED:
            self.initialize()
        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            model_config = AutoConfig.from_pretrained(
                self.settings.model_path, local_files_only=True, trust_remote_code=False
            )
            if not getattr(model_config, "use_sliding_window", False):
                model_config.sliding_window = None
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.settings.model_path, local_files_only=True, trust_remote_code=False
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.settings.model_path, config=model_config,
                local_files_only=True, trust_remote_code=False,
                torch_dtype=dtype, attn_implementation="eager",
            ).to(self._device)
            if self.settings.adapter_path:
                from peft import PeftModel
                self._model = PeftModel.from_pretrained(
                    self._model, str(self.settings.adapter_path), is_trainable=False
                )
            self._model.eval()
            self._checkpoint = self.settings.model_path.resolve()
            self._state = ModelState.LOADED
        except Exception:
            self._state = ModelState.ERROR
            raise

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self._state != ModelState.LOADED or self._model is None:
            raise RuntimeError("本地 Transformers 模型尚未加载")
        import torch
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})
        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = (request.system_prompt + "\n" if request.system_prompt else "") + request.prompt + "\n回答："
        encoded = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        encoded = {key: value.to(self._device) for key, value in encoded.items()}
        prompt_length = encoded["input_ids"].shape[1]
        torch.manual_seed(request.seed)
        if self._device == "cuda":
            torch.cuda.manual_seed_all(request.seed)
        kwargs: dict[str, Any] = {
            "max_new_tokens": request.max_tokens,
            "do_sample": request.temperature > 0,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if request.temperature > 0:
            kwargs.update(temperature=request.temperature, top_p=request.top_p)
        else:
            kwargs.update(temperature=None, top_p=None, top_k=None)
        with self._inference_lock, torch.inference_mode():
            output = self._model.generate(**encoded, **kwargs)
        new_tokens = output[0][prompt_length:]
        return GenerationResponse(
            self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), self.architecture,
            "local_length_or_eos", prompt_tokens=prompt_length, completion_tokens=len(new_tokens),
            metadata={"backend": "transformers", "device": self._device, "local_only": True},
        )

    def predict(self, request: ModelRequest) -> ModelResponse:
        return structured_local_prediction(self, request, self.settings.max_tokens, self.settings.seed)

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        super().unload()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def status(self) -> dict[str, Any]:
        status = super().status()
        status.update({
            "backend": "transformers", "device": self._device,
            "adapter_path": str(self.settings.adapter_path) if self.settings.adapter_path else None,
            "local_only": True,
        })
        return status
