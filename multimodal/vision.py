from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import av
from PIL import Image

from multimodal.safetensors_io import SafeTensorFile


class QwenVisionAnalyzer:
    def __init__(self, model_path: str | Path, max_tokens: int = 256) -> None:
        self.model_path = Path(model_path)
        self.max_tokens = max_tokens
        self.model: Any = None
        self.processor: Any = None
        self.device = "cpu"
        self.resource_mode = "not_loaded"
        self.model_architecture = "unknown"

    def load(self) -> QwenVisionAnalyzer:
        if not (self.model_path / "config.json").is_file():
            raise FileNotFoundError(f"视觉模型不存在：{self.model_path}")
        import torch
        from transformers import AutoProcessor
        free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        self.device = "cuda" if free >= 5 * 1024**3 else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True, use_fast=False)
        try:
            self.model = self._stream_load(dtype, self.device)
        except torch.OutOfMemoryError:
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.device = "cpu"
            self.model = self._stream_load(torch.bfloat16, "cpu")
        self.resource_mode = f"streamed_safetensors_{self.device}"
        return self

    def _stream_load(self, dtype: Any, device: str) -> Any:
        import torch
        from accelerate import init_empty_weights
        from accelerate.utils import set_module_tensor_to_device
        from transformers import AutoConfig, Qwen2VLForConditionalGeneration
        index = json.loads((self.model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = sorted(set(index["weight_map"].values()))
        if any(Path(shard).is_absolute() or ".." in Path(shard).parts for shard in shards):
            raise ValueError("视觉权重索引包含越界路径")
        config = AutoConfig.from_pretrained(self.model_path, local_files_only=True)
        self.model_architecture = getattr(config, "architectures", ["unknown"])[0]
        if getattr(config, "model_type", "qwen2_vl") == "qwen2_vl":
            model_class = Qwen2VLForConditionalGeneration
        elif getattr(config, "model_type", None) == "qwen2_5_vl":
            from transformers import AutoModelForImageTextToText
            model_class = AutoModelForImageTextToText
        else:
            raise ValueError(f"暂不支持的本地视觉架构：{self.model_architecture}")
        with init_empty_weights(include_buffers=False):
            model = model_class.from_config(config) if getattr(config, "model_type", None) == "qwen2_5_vl" else model_class(config)
        loaded = set()
        for shard in shards:
            with SafeTensorFile(self.model_path / shard) as handle:
                for key in handle.keys():
                    tensor = handle.get_tensor(key)
                    try:
                        set_module_tensor_to_device(model, key, device, value=tensor, dtype=dtype)
                    finally:
                        loaded.add(key)
                        del tensor
        expected = {name for name, _ in model.named_parameters()}
        missing = expected - loaded
        if missing == {"lm_head.weight"} and "model.embed_tokens.weight" in loaded:
            missing.clear()
        if missing:
            raise ValueError(f"视觉权重缺少张量：{sorted(missing)[:12]}")
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        uninitialized = [name for name, parameter in model.named_parameters() if parameter.is_meta]
        if uninitialized:
            raise RuntimeError(f"视觉权重未初始化：{uninitialized[:12]}")
        model.to(device)
        model.eval()
        return model

    def analyze_image(self, path: str | Path, prompt: str) -> str:
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((640, 640))
            return self._generate([image], prompt)

    def analyze_video(self, path: str | Path, prompt: str, frame_count: int = 4) -> str:
        if not 1 <= frame_count <= 16:
            raise ValueError("视频抽帧数必须位于 1 到 16")
        frames = self._sample_frames(path, frame_count)
        if not frames:
            raise ValueError("视频中未读取到图像帧")
        return self._generate(frames, prompt + "\n这些帧按时间顺序排列，请说明变化，不要补造未出现的内容。")

    def analyze_scene(self, path: str | Path, prompt: str, frame_count: int = 3) -> str:
        if not 2 <= frame_count <= 8:
            raise ValueError("场景复核采样数必须位于 2 到 8")
        frames = self._sample_frames(path, frame_count, include_last=True)
        if len(frames) < 2:
            raise ValueError("场景可用帧不足，无法进行多帧主体复核")
        return self._generate(frames, prompt)

    def _generate(self, images: list[Image.Image], prompt: str) -> str:
        if self.model is None:
            raise RuntimeError("视觉模型未加载")
        import torch
        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None,
            )
        prompt_length = inputs["input_ids"].shape[1]
        return self.processor.batch_decode(
            output[:, prompt_length:], skip_special_tokens=True
        )[0].strip()

    @staticmethod
    def _sample_frames(path: str | Path, count: int, include_last: bool = False) -> list[Image.Image]:
        frames = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
            if duration <= 0:
                last_image = None
                for index, frame in enumerate(container.decode(video=0)):
                    if index % 10 == 0 and len(frames) < count:
                        image = frame.to_image()
                        image.thumbnail((640, 640))
                        frames.append(image)
                    if include_last:
                        last_image = frame.to_image()
                        last_image.thumbnail((640, 640))
                    elif len(frames) >= count:
                        break
                if include_last and last_image is not None:
                    if frames:
                        frames[-1] = last_image
                    else:
                        frames.append(last_image)
                return frames
            ratios = (
                [index / (count - 1) if index < count - 1 else 0.999 for index in range(count)]
                if include_last and count > 1 else [0.999] if include_last else
                [(index + 1) / (count + 1) for index in range(count)]
            )
            for ratio in ratios:
                container.seek(int(duration * ratio * 1_000_000))
                selected = None
                for frame in container.decode(video=0):
                    selected = frame
                    if ratio < 0.999:
                        break
                if selected is not None:
                    image = selected.to_image()
                    image.thumbnail((640, 640))
                    frames.append(image)
        return frames

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
