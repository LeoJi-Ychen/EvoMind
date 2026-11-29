from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageOps


class PixelArtProcessor:
    def __init__(self, enabled: bool = True, palette: int = 24, block_size: int = 4) -> None:
        if not 4 <= palette <= 64:
            raise ValueError("像素风调色板颜色数必须位于 4 到 64")
        if not 1 <= block_size <= 16:
            raise ValueError("像素块尺寸必须位于 1 到 16")
        self.enabled = enabled
        self.palette = palette
        self.block_size = block_size

    def prompt(self, prompt: str) -> str:
        if not self.enabled:
            return prompt
        return (
            "Pixel art, bold large color blocks, limited palette, clean geometric silhouettes, "
            "flat shading, crisp pixel clusters, retro game aesthetic, no photorealism. " + prompt
        )

    def negative_prompt(self) -> str:
        if not self.enabled:
            return ""
        return ", photorealistic, photo, realistic, 3d render, smooth gradients, intricate texture, anti-aliasing"

    def process_image(self, image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        if not self.enabled:
            return image
        small = image.resize(
            (max(32, image.width // self.block_size), max(32, image.height // self.block_size)),
            Image.Resampling.BILINEAR,
        )
        quantized = small.quantize(
            colors=self.palette, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE,
        ).convert("RGB")
        return ImageOps.pad(
            quantized, image.size, method=Image.Resampling.NEAREST, centering=(0.5, 0.5),
        )

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        return np.asarray(self.process_image(Image.fromarray(frame)), dtype=np.uint8)

    def process_frames(self, frames: np.ndarray) -> np.ndarray:
        return np.stack([self.process_frame(frame) for frame in frames]).astype(np.uint8)

    def status(self) -> dict[str, Any]:
        return {
            "style": "pixel_art_large_color_blocks" if self.enabled else "natural",
            "palette": self.palette if self.enabled else None,
            "block_size": self.block_size if self.enabled else None,
            "postprocess": "downsample_quantize_nearest_pad" if self.enabled else "disabled",
        }
