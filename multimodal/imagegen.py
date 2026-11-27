from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image


def clip_prompt(prompt: str, max_words: int = 45) -> str:
    return " ".join(prompt.split()[:max_words]).strip()


class StableDiffusionImageGenerator:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.pipeline: Any = None
        self.device = "cpu"

    def load(self) -> StableDiffusionImageGenerator:
        if not (self.model_path / "model_index.json").is_file():
            raise FileNotFoundError(f"图像生成模型不存在：{self.model_path}")
        import torch
        from diffusers import StableDiffusionPipeline
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.pipeline = StableDiffusionPipeline.from_pretrained(
            self.model_path, torch_dtype=dtype, safety_checker=None, variant="fp16",
            requires_safety_checker=False, local_files_only=True,
        ).to(self.device)
        self.pipeline.enable_attention_slicing()
        self.pipeline.enable_vae_slicing()
        self.pipeline.set_progress_bar_config(disable=True)
        return self

    def generate(
        self,
        prompt: str,
        destination: str | Path,
        width: int = 512,
        height: int = 512,
        steps: int = 12,
        guidance: float = 6.5,
        seed: int = 42,
        negative_prompt: str = "text, watermark, logo, blurry, low quality, deformed",
    ) -> dict:
        if self.pipeline is None:
            raise RuntimeError("图像生成模型未加载")
        prompt = clip_prompt(prompt)
        if not prompt or len(prompt) > 800:
            raise ValueError("图像提示词长度应为 1 到 800 字符")
        if width % 64 or height % 64 or not 256 <= width <= 768 or not 256 <= height <= 768:
            raise ValueError("图像尺寸必须是 64 的倍数，且位于 256 到 768 之间")
        if not 1 <= steps <= 50:
            raise ValueError("生成步数必须位于 1 到 50")
        import torch
        generator = torch.Generator(device=self.device).manual_seed(seed)
        result = self.pipeline(
            prompt=prompt, width=width, height=height,
            num_inference_steps=steps, guidance_scale=guidance, generator=generator,
            negative_prompt=negative_prompt,
        )
        image = result.images[0]
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format="PNG")
        return {
            "path": str(path), "width": width, "height": height, "steps": steps, "seed": seed,
            "requires_user_review": True,
            "notice": "图像由生成模型产生，未启用独立内容安全审查模型，请人工审核内容与适用性。",
        }

    def unload(self) -> None:
        self.pipeline = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class StableDiffusionImg2ImgGenerator(StableDiffusionImageGenerator):
    def load(self) -> StableDiffusionImg2ImgGenerator:
        if not (self.model_path / "model_index.json").is_file():
            raise FileNotFoundError(f"图像生成模型不存在：{self.model_path}")
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
            self.model_path, torch_dtype=dtype, safety_checker=None, variant="fp16",
            requires_safety_checker=False, local_files_only=True,
        ).to(self.device)
        self.pipeline.enable_attention_slicing()
        self.pipeline.enable_vae_slicing()
        self.pipeline.set_progress_bar_config(disable=True)
        return self

    def generate_continuation(
        self,
        prompt: str,
        reference: Image.Image,
        destination: str | Path,
        strength: float = 0.35,
        steps: int = 12,
        guidance: float = 6.5,
        seed: int = 42,
        negative_prompt: str = "text, watermark, logo, blurry, low quality, deformed",
    ) -> dict:
        if self.pipeline is None:
            raise RuntimeError("img2img 模型未加载")
        if not 0.05 <= strength <= 0.8:
            raise ValueError("延续强度必须位于 0.05 到 0.8")
        prompt = clip_prompt(prompt)
        if not prompt or len(prompt) > 800:
            raise ValueError("图像提示词长度应为 1 到 800 字符")
        if not 1 <= steps <= 50:
            raise ValueError("生成步数必须位于 1 到 50")
        import torch
        generator = torch.Generator(device=self.device).manual_seed(seed)
        result = self.pipeline(
            prompt=prompt, image=reference.convert("RGB"), strength=strength,
            num_inference_steps=steps, guidance_scale=guidance, generator=generator,
            negative_prompt=negative_prompt,
        )
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        result.images[0].save(path, format="PNG")
        return {
            "path": str(path), "strength": strength, "steps": steps, "seed": seed,
            "mode": "previous_frame_img2img", "requires_user_review": True,
        }
