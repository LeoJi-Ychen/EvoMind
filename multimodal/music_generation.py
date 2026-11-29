from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from multimodal.encoder import MediaEncoder


class StableAudioGenerator:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        self.pipeline: Any = None
        self.device = "cpu"

    @property
    def available(self) -> bool:
        if not (self.model_path / "model_index.json").is_file():
            return False
        for component in ("transformer", "vae", "text_encoder", "projection_model"):
            directory = self.model_path / component
            if not (directory / "config.json").is_file():
                return False
            if not any(path.suffix in {".safetensors", ".bin"} for path in directory.iterdir() if path.is_file()):
                return False
        return (self.model_path / "scheduler" / "scheduler_config.json").is_file()

    def load(self) -> StableAudioGenerator:
        if not self.available:
            raise FileNotFoundError(
                f"本地 Stable Audio 权重不完整：{self.model_path}；不会自动下载或切换到在线推理"
            )
        import torch
        from diffusers import StableAudioPipeline
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipeline = StableAudioPipeline.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            local_files_only=True,
        )
        if self.device == "cuda":
            self.pipeline.enable_model_cpu_offload()
        else:
            self.pipeline.to("cpu")
        self.pipeline.set_progress_bar_config(disable=True)
        return self

    def generate(
        self, prompt: str, destination: str | Path, duration_seconds: float = 10.0,
        steps: int = 100, seed: int = 42,
        progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("本地音频模型尚未加载")
        if not 0.5 <= duration_seconds <= 300 or not math.isfinite(duration_seconds):
            raise ValueError("神经音乐生成长度必须位于 0.5 到 300 秒")
        if not 10 <= steps <= 200:
            raise ValueError("音频去噪步数必须位于 10 到 200")
        import torch
        chunk_seconds = min(10.0, float(self.pipeline.projection_model.config.max_value))
        if chunk_seconds <= 0:
            raise ValueError("音频模型的时间条件配置无效")
        overlap = 0.25
        count = max(1, math.ceil((duration_seconds - overlap) / (chunk_seconds - overlap)))
        clips = []
        records = []
        for index in range(count):
            remaining = duration_seconds - index * (chunk_seconds - overlap)
            seconds = min(chunk_seconds, remaining + (overlap if index else 0.0))
            if seconds < 0.1:
                break
            if progress:
                progress(f"神经音乐片段 {index + 1}/{count}，{steps} 步去噪")
            generator = torch.Generator(device="cpu").manual_seed(seed + index)
            result = self.pipeline(
                prompt=prompt,
                negative_prompt="low quality, distorted, noisy, clipping",
                audio_start_in_s=0.0, audio_end_in_s=seconds,
                num_inference_steps=steps, guidance_scale=7.0,
                num_waveforms_per_prompt=1, generator=generator,
                callback=lambda current, total, _: progress(
                    f"音乐片段 {index + 1}/{count}：去噪 {current + 1}/{total}"
                ) if progress else None,
            )
            samples = result.audios[0].T.detach().float().cpu().numpy().astype(np.float32)
            if samples.size == 0:
                raise ValueError("音频模型返回空采样")
            if index:
                fade = min(int(overlap * self.pipeline.vae.sampling_rate), len(samples), len(clips[-1]))
                if fade:
                    clips[-1][-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
                    samples[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
                    samples = samples[fade:]
            clips.append(samples)
            records.append({"index": index + 1, "requested_seconds": seconds, "samples": len(samples), "seed": seed + index})
        audio = np.concatenate(clips, axis=0)
        rate = int(self.pipeline.vae.sampling_rate)
        target_count = max(1, round(duration_seconds * rate))
        audio = audio[:target_count]
        if audio.ndim == 1:
            audio = audio[:, None]
        peak = float(np.max(np.abs(audio)))
        if not np.isfinite(peak) or peak <= 1e-8:
            raise ValueError("音频模型输出静音或无效采样，未交付为音乐")
        if peak > 0.98:
            audio *= 0.98 / peak
        media = MediaEncoder.write_mp3(audio, rate, destination)
        return {
            **media, "backend": "stable_audio_local_diffusers", "sample_rate": rate,
            "channels": audio.shape[1], "duration_seconds": len(audio) / rate,
            "segments": records, "steps": steps,
            "continuity": "shared_prompt_and_equal_power_crossfade_not_melodic_guarantee",
            "notice": "本地神经网络音频生成；不保证歌词、人声、旋律一致性或商业级音质，请试听并审核许可。",
        }

    def unload(self) -> None:
        self.pipeline = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
