from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(slots=True)
class ContinuityScore:
    luminance_ssim: float
    mean_absolute_difference: float
    histogram_correlation: float

    def to_dict(self) -> dict[str, float]:
        return {
            "luminance_ssim": round(self.luminance_ssim, 4),
            "mean_absolute_difference": round(self.mean_absolute_difference, 4),
            "histogram_correlation": round(self.histogram_correlation, 4),
        }


class TemporalContinuityController:
    @staticmethod
    def reference_frame(history: list[Image.Image]) -> Image.Image:
        if not history:
            raise ValueError("缺少上一分镜参考帧")
        return history[-1].convert("RGB").copy()

    @staticmethod
    def compare(reference: Image.Image, candidate: Image.Image) -> ContinuityScore:
        first = TemporalContinuityController._gray(reference)
        second = TemporalContinuityController._gray(candidate)
        first_mean, second_mean = float(first.mean()), float(second.mean())
        first_std, second_std = float(first.std()), float(second.std())
        covariance = float(((first - first_mean) * (second - second_mean)).mean())
        luminance = (2 * first_mean * second_mean + 2.55) / (first_mean**2 + second_mean**2 + 2.55)
        contrast = (2 * first_std * second_std + 7.65) / (first_std**2 + second_std**2 + 7.65)
        structure = (covariance + 3.825) / (first_std * second_std + 3.825) if first_std and second_std else 1.0
        ssim = max(-1.0, min(luminance * contrast * structure, 1.0))
        mad = float(np.abs(first - second).mean() / 255.0)
        first_hist = np.histogram(first, bins=32, range=(0, 255), density=True)[0]
        second_hist = np.histogram(second, bins=32, range=(0, 255), density=True)[0]
        denominator = float(np.linalg.norm(first_hist) * np.linalg.norm(second_hist))
        correlation = float(np.dot(first_hist, second_hist) / denominator) if denominator else 1.0
        return ContinuityScore(ssim, mad, correlation)

    @staticmethod
    def transition_frames(
        previous: Image.Image, current: Image.Image, count: int = 6
    ) -> list[Image.Image]:
        if count <= 0:
            return []
        first = previous.convert("RGB").resize((640, 480))
        second = current.convert("RGB").resize((640, 480))
        frames = []
        for index in range(1, count + 1):
            alpha = index / (count + 1)
            blended = Image.blend(first, second, alpha)
            if index <= count // 2:
                blended = blended.filter(ImageFilter.GaussianBlur(radius=0.35))
            frames.append(blended)
        return frames

    @staticmethod
    def _gray(image: Image.Image) -> np.ndarray:
        return np.asarray(image.convert("L").resize((96, 72)), dtype=np.float64)
