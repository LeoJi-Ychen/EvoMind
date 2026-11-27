from __future__ import annotations

from pathlib import Path
from typing import Any

import av
from PIL import Image


class QwenVisionAnalyzer:
    def __init__(self, model_path: str | Path, max_tokens: int = 256) -> None:
        self.model_path = Path(model_path)
        self.max_tokens = max_tokens
        self.model: Any = None
        self.processor: Any = None
        self.device = "cpu"

    def load(self) -> QwenVisionAnalyzer:
        if not (self.model_path / "config.json").is_file():
            raise FileNotFoundError(f"视觉模型不存在：{self.model_path}")
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True, use_fast=False)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_path, local_files_only=True, torch_dtype=dtype,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()
        return self

    def analyze_image(self, path: str | Path, prompt: str) -> str:
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((768, 768))
            return self._generate([image], prompt)

    def analyze_video(self, path: str | Path, prompt: str, frame_count: int = 4) -> str:
        if not 1 <= frame_count <= 16:
            raise ValueError("视频抽帧数必须位于 1 到 16")
        frames = self._sample_frames(path, frame_count)
        if not frames:
            raise ValueError("视频中未读取到图像帧")
        return self._generate(frames, prompt + "\n这些帧按时间顺序排列，请说明变化，不要补造未出现的内容。")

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
    def _sample_frames(path: str | Path, count: int) -> list[Image.Image]:
        frames = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
            if duration <= 0:
                for index, frame in enumerate(container.decode(video=0)):
                    if index % 10 == 0:
                        image = frame.to_image()
                        image.thumbnail((768, 768))
                        frames.append(image)
                    if len(frames) >= count:
                        break
                return frames
            for index in range(count):
                ratio = (index + 1) / (count + 1)
                container.seek(int(duration * ratio * 1_000_000))
                for frame in container.decode(video=0):
                    image = frame.to_image()
                    image.thumbnail((768, 768))
                    frames.append(image)
                    break
        return frames

    def unload(self) -> None:
        self.model = None
        self.processor = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
