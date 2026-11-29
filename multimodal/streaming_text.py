from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import Any, Callable

from models.base import ModelState
from multimodal.safetensors_io import SafeTensorFile


class StreamingT5Encoder:
    def __init__(
        self,
        model_directory: str | Path,
        cache_directory: str | Path,
        dtype: str = "float32",
        cache_items: int = 32,
        progress: Callable[[int, int], None] | None = None,
        device: str = "cpu",
    ) -> None:
        self.directory = Path(model_directory)
        self.cache_directory = Path(cache_directory)
        self.cache_directory.mkdir(parents=True, exist_ok=True)
        self.dtype_name = dtype
        self.cache_items = max(1, cache_items)
        self.progress = progress
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("T5 编码设备必须是 auto、cpu 或 cuda")
        self.requested_device = device
        self.device = "cpu"
        self.gpu_fallback = False
        self._state = ModelState.UNINITIALIZED
        self._index: dict[str, Path] | None = None
        self.config: Any = None
        self.tokenizer: Any = None
        self.dtype: Any = None

    def initialize(self) -> None:
        from transformers import AutoTokenizer, T5Config
        import torch

        self.config = T5Config.from_pretrained(self.directory / "text_encoder", local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.directory / "tokenizer", local_files_only=True)
        self.dtype = getattr(torch, self.dtype_name)
        self.device = self._select_device()
        self._state = ModelState.READY

    def _select_device(self) -> str:
        import torch
        if self.requested_device == "cpu":
            return "cpu"
        if not torch.cuda.is_available():
            if self.requested_device == "cuda":
                raise RuntimeError("已指定 T5 CUDA 编码，但当前没有可用 CUDA 设备")
            return "cpu"
        try:
            free = torch.cuda.mem_get_info()[0]
        except (RuntimeError, OSError):
            free = 0
        if self.requested_device == "cuda" and free < 3 * 1024**3:
            raise RuntimeError("T5 CUDA 编码需要至少 3GiB 可用显存")
        return "cuda" if free >= 3 * 1024**3 else "cpu"

    def encode(self, text: str, allow_empty: bool = False) -> dict[str, Any]:
        import torch

        if self._state in {ModelState.UNINITIALIZED, ModelState.UNLOADED}:
            self.initialize()
        if not allow_empty and (not isinstance(text, str) or not text.strip()):
            raise ValueError("视频提示文本不能为空")
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        path = self.cache_directory / f"{key}.pt"
        source_token_count = self._source_token_count(text)
        if path.is_file():
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if "source_token_count" not in payload:
                payload.update({
                    "source_token_count": source_token_count,
                    "truncated": source_token_count > int(payload["attention_mask"].shape[-1]),
                })
                self._save_cache(path, payload)
            return payload
        try:
            return self._encode_uncached(text, path, key, source_token_count)
        except (torch.OutOfMemoryError, MemoryError):
            if self.device != "cuda":
                raise
            self.device = "cpu"
            self.gpu_fallback = True
            gc.collect()
            torch.cuda.empty_cache()
            return self._encode_uncached(text, path, key, source_token_count)

    def _encode_uncached(self, text: str, path: Path, key: str, source_token_count: int) -> dict[str, Any]:
        import torch
        if self._index is None:
            self._index = self._build_index()
        encoded = self.tokenizer(
            text, return_tensors="pt", padding="max_length", max_length=128, truncation=True,
        )
        attention_mask = encoded["attention_mask"].to(torch.bool)
        with torch.inference_mode():
            embedding = self._embedding().to(self.device)
            hidden = embedding(encoded["input_ids"].to(self.device))
            del embedding
            if self.device == "cuda":
                torch.cuda.empty_cache()
            mask = (
                1.0 - attention_mask[:, None, None, :].to(self.device).to(self.dtype)
            ) * torch.finfo(self.dtype).min
            position_bias = None
            for index in range(self.config.num_layers):
                block = self._block(index)
                result = block(
                    hidden_states=hidden, attention_mask=mask,
                    position_bias=position_bias, return_dict=False,
                    cache_position=torch.arange(hidden.shape[1], device=hidden.device),
                )
                hidden = result[0]
                if index == 0:
                    position_bias = result[1]
                del block
                if (index + 1) % 4 == 0 or index + 1 == self.config.num_layers:
                    gc.collect()
                    if self.device == "cuda":
                        torch.cuda.empty_cache()
                    if self.progress:
                        self.progress(index + 1, self.config.num_layers)
            hidden = self._final_norm()(hidden)
        payload = {
            "embeddings": hidden.detach().cpu(), "attention_mask": attention_mask,
            "source": "layer_streaming_t5_encoder", "text_sha256": key,
            "source_token_count": source_token_count,
            "encoded_token_count": int(attention_mask.sum()),
            "truncated": source_token_count > int(encoded["input_ids"].shape[-1]),
        }
        self._save_cache(path, payload)
        return payload

    def _source_token_count(self, text: str) -> int:
        encoded = self.tokenizer(text, add_special_tokens=True, truncation=False)
        identifiers = encoded["input_ids"]
        return int(identifiers.shape[-1] if hasattr(identifiers, "shape") else len(identifiers))

    def compact_text(self, text: str, max_tokens: int = 128) -> tuple[str, dict[str, Any]]:
        if max_tokens < 16:
            raise ValueError("T5 提示压缩预算不能低于 16 tokens")
        identifiers = self.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
        if len(identifiers) <= max_tokens:
            return text, {"compacted": False, "original_tokens": len(identifiers)}
        prefix_count = max_tokens * 2 // 3
        prefix = identifiers[:prefix_count]
        suffix = identifiers[-(max_tokens - prefix_count):]
        compact = self.tokenizer.decode(prefix + suffix, skip_special_tokens=True)
        return compact, {
            "compacted": True, "method": "explicit_prefix_suffix_for_t5",
            "original_tokens": len(identifiers), "output_tokens": len(prefix) + len(suffix),
        }

    def _save_cache(self, path: Path, payload: dict[str, Any]) -> None:
        import torch
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        self._trim_cache()

    def _build_index(self) -> dict[str, Path]:
        index: dict[str, Path] = {}
        shards = sorted((self.directory / "text_encoder").glob("model-*.safetensors"))
        if not shards:
            raise FileNotFoundError("LTX 文本编码器分片不存在")
        for shard in shards:
            with SafeTensorFile(shard) as handle:
                for key in handle.keys():
                    index[key] = shard
        return index

    def _tensors(self, prefix: str) -> dict[str, Any]:
        tensors = {}
        grouped: dict[Path, list[str]] = {}
        for key, shard in self._index.items():
            if key.startswith(prefix):
                grouped.setdefault(shard, []).append(key)
        for shard, keys in grouped.items():
            with SafeTensorFile(shard) as handle:
                for key in keys:
                    tensor = handle.get_tensor(key, copy=False)
                    if self.device == "cuda":
                        tensor = tensor.to(self.device)
                        if tensor.dtype != self.dtype:
                            tensor = tensor.to(self.dtype)
                    elif tensor.dtype != self.dtype:
                        tensor = tensor.to(self.dtype)
                    else:
                        tensor = tensor.clone()
                    tensors[key[len(prefix):]] = tensor
        return tensors

    def _embedding(self) -> Any:
        import torch
        tensors = self._tensors("shared.")
        if "weight" not in tensors:
            raise ValueError("LTX 文本编码器缺少 shared.weight")
        return torch.nn.Embedding.from_pretrained(tensors["weight"], freeze=True)

    def _block(self, index: int) -> Any:
        from transformers.models.t5.modeling_t5 import T5Block
        import torch
        with torch.device(self.device):
            block = T5Block(self.config, has_relative_attention_bias=index == 0, layer_idx=index)
        block.load_state_dict(self._tensors(f"encoder.block.{index}."), strict=True)
        return block.to(self.dtype).eval()

    def _final_norm(self) -> Any:
        from transformers.models.t5.modeling_t5 import T5LayerNorm
        import torch
        with torch.device(self.device):
            norm = T5LayerNorm(self.config.d_model, eps=self.config.layer_norm_epsilon)
        norm.load_state_dict(self._tensors("encoder.final_layer_norm."), strict=True)
        return norm.to(self.dtype).eval()

    def _trim_cache(self) -> None:
        files = sorted(self.cache_directory.glob("*.pt"), key=lambda path: path.stat().st_mtime, reverse=True)
        for path in files[self.cache_items:]:
            path.unlink(missing_ok=True)

    def status(self) -> dict[str, Any]:
        return {
            "strategy": "layer_streaming_t5_encoder",
            "layers": self.config.num_layers if self.config else None,
            "cache_directory": str(self.cache_directory),
            "cached_embeddings": len(list(self.cache_directory.glob("*.pt"))),
            "state": self._state.value,
            "memory_scope": "embedding_and_one_encoder_block_at_a_time",
            "device": self.device,
            "requested_device": self.requested_device,
            "gpu_fallback_to_cpu": self.gpu_fallback,
        }

    def close(self) -> None:
        self._index = None
        self.tokenizer = None
        gc.collect()
        self._state = ModelState.UNLOADED
