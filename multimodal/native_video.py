from __future__ import annotations

import gc
import time
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
from typing import Any, Callable

from models.base import ModelState
from multimodal.streaming_text import StreamingT5Encoder
from multimodal.pixelart import PixelArtProcessor


_MISSING = object()


@contextmanager
def _synchronous_tensor_transfers():
    import accelerate.utils
    import diffusers.models.model_loading_utils as loading_utils
    original = accelerate.utils.set_module_tensor_to_device

    def synchronous(module, name, device, **kwargs):
        kwargs["non_blocking"] = False
        try:
            return original(module, name, device, **kwargs)
        except Exception as exc:
            import os
            if os.environ.get("EVOMIND_TRACE_TENSOR_DEVICES") == "1":
                value = kwargs.get("value")
                print(
                    f"tensor_device_error name={name} device={device} shape={getattr(value, 'shape', None)} "
                    f"dtype={getattr(value, 'dtype', None)} error={type(exc).__name__}: {exc}",
                    flush=True,
                )
            raise

    with patch("accelerate.utils.set_module_tensor_to_device", synchronous), patch(
        "diffusers.models.model_loading_utils.set_module_tensor_to_device", synchronous,
    ):
        yield


def _uint8_video_frames(processor: Any, video: Any):
    import numpy as np
    outputs = []
    for batch in video:
        frames = batch.permute(1, 0, 2, 3)
        converted = np.empty(
            (frames.shape[0], frames.shape[2], frames.shape[3], frames.shape[1]), dtype=np.uint8,
        )
        for start in range(0, len(frames), 4):
            chunk = processor.postprocess(frames[start:start + 4], output_type="np")
            np.clip(chunk, 0, 1, out=chunk)
            chunk *= 255
            np.rint(chunk, out=chunk)
            converted[start:start + len(chunk)] = chunk.astype(np.uint8)
        outputs.append(converted)
    return np.stack(outputs)


@contextmanager
def _uint8_video_output(pipeline: Any):
    processor = getattr(pipeline, "video_processor", None)
    if processor is None:
        yield
        return
    original = processor.postprocess_video

    def postprocess(video, output_type="np"):
        if output_type != "np":
            return original(video, output_type=output_type)
        return _uint8_video_frames(processor, video)

    with patch.object(processor, "postprocess_video", new=postprocess):
        yield


@contextmanager
def _vae_decode_progress(pipeline: Any, progress: Callable[[str], None] | None):
    decoder = getattr(getattr(pipeline, "vae", None), "decoder", None)
    if progress is None or decoder is None:
        yield
        return

    def completed(_module, _inputs, _output):
        progress("VAE 空间分块解码完成")

    handle = decoder.register_forward_hook(completed)
    try:
        yield
    finally:
        handle.remove()


class _SafeTensorCheckpoint(dict):
    def __init__(self, handle) -> None:
        self.handle = handle
        self.remaining = set(handle.keys())

    def keys(self):
        return list(self.remaining)

    def __iter__(self):
        return iter(list(self.remaining))

    def __len__(self):
        return len(self.remaining)

    def __contains__(self, key):
        return key in self.remaining

    def __getitem__(self, key):
        if key not in self.remaining:
            raise KeyError(key)
        return self.handle.get_tensor(key)

    def pop(self, key, default=_MISSING):
        if key not in self.remaining:
            if default is _MISSING:
                raise KeyError(key)
            return default
        tensor = self[key]
        self.remaining.remove(key)
        return tensor


class NativeVideoBackend:
    def __init__(
        self,
        model_directory: str | Path,
        encoder: StreamingT5Encoder | None = None,
        offload_mode: str = "sequential",
        prompt_compactor: Callable[[str], str] | None = None,
        pixel_art: PixelArtProcessor | None = None,
    ) -> None:
        self.directory = Path(model_directory)
        self.pixel_art = pixel_art or PixelArtProcessor()
        self.offload_mode = offload_mode
        self.prompt_compactor = prompt_compactor
        self.last_prompt_compaction: dict[str, Any] = {}
        self._prepared_prompt: str | None = None
        self.encoder = encoder or StreamingT5Encoder(
            self.directory, self.directory.parent.parent / "data" / "embeddings", device="auto",
        )
        self.pipeline: Any = None
        self.device = "cpu"
        self.dtype: Any = None
        self._state = ModelState.UNINITIALIZED

    @property
    def checkpoint_path(self) -> Path:
        return self.directory / "ltxv-2b-0.9.8-distilled-fp8.safetensors"

    def load(self, progress: Callable[[str], None] | None = None) -> NativeVideoBackend:
        import torch
        from diffusers import (
            AutoencoderKLLTXVideo,
            LTXImageToVideoPipeline,
            LTXVideoTransformer3DModel,
        )
        from multimodal.ltx_scheduler import LTXDistilledScheduler

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint = self.checkpoint_path
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        try:
            if not checkpoint.is_file():
                raise FileNotFoundError(f"LTX 原生视频权重不存在：{checkpoint}")
            from multimodal.safetensors_io import SafeTensorFile
            with _synchronous_tensor_transfers(), SafeTensorFile(checkpoint) as handle:
                weights = _SafeTensorCheckpoint(handle)
                if progress:
                    progress("LTX Transformer：CPU 流式装载")
                transformer = LTXVideoTransformer3DModel.from_single_file(
                    weights, config=str(self.directory / "transformer"),
                    torch_dtype=self.dtype, local_files_only=True, device="cpu",
                )
                gc.collect()
                if progress:
                    progress("LTX VAE：CPU 流式装载")
                vae = AutoencoderKLLTXVideo.from_single_file(
                    weights, config=str(self.directory / "native_vae" / "vae"),
                    torch_dtype=self.dtype, local_files_only=True, device="cpu",
                )
                scheduler = LTXDistilledScheduler.from_pretrained(self.directory / "scheduler")
                self.pipeline = LTXImageToVideoPipeline(
                    scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=None,
                    transformer=transformer,
                )
                self.pipeline.set_progress_bar_config(disable=True)
                self.pipeline.vae.enable_tiling(
                    tile_sample_min_height=320, tile_sample_min_width=320,
                    tile_sample_stride_height=256, tile_sample_stride_width=256,
                    tile_sample_min_num_frames=16, tile_sample_stride_num_frames=8,
                )
                self.pipeline.vae.use_framewise_decoding = True
                self.pipeline.vae.use_framewise_encoding = True
                if self.offload_mode not in {"model", "sequential", "none"}:
                    raise ValueError(f"不支持的卸载模式：{self.offload_mode}")
                if progress:
                    progress(f"LTX 设备调度：{self.offload_mode}；VAE 分块解码")
                if self.device == "cuda" and self.offload_mode == "model":
                    self.pipeline.enable_model_cpu_offload()
                elif self.device == "cuda" and self.offload_mode == "sequential":
                    self.pipeline.enable_sequential_cpu_offload()
                elif self.offload_mode == "none":
                    self.pipeline.to(self.device)
                self.encoder.initialize()
            self._state = ModelState.LOADED
            return self
        except Exception:
            self.unload()
            raise

    def prepare_prompt(self, prompt: str) -> str:
        self.last_prompt_compaction = {}
        if getattr(self.encoder, "_state", None) in {ModelState.UNINITIALIZED, ModelState.UNLOADED}:
            self.encoder.initialize()
        if hasattr(self.encoder, "_source_token_count"):
            original_count = self.encoder._source_token_count(prompt)
            if original_count > 128:
                if self.prompt_compactor is not None:
                    prompt = self.prompt_compactor(prompt)
                    self.last_prompt_compaction = {
                        "method": "local_model_compaction", "original_tokens": original_count,
                    }
                if self.encoder._source_token_count(prompt) > 128:
                    prompt, self.last_prompt_compaction = self.encoder.compact_text(prompt, 128)
                    self.last_prompt_compaction["original_tokens"] = original_count
        self._prepared_prompt = prompt
        return prompt

    def prepare_conditioning(
        self, prompt: str, stage_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        prompt = self.prepare_prompt(prompt)
        self.encoder.progress = (
            lambda current, total: stage_progress(f"T5 文本编码 {current}/{total}")
        ) if stage_progress else None
        try:
            result = self.encoder.encode(prompt)
        finally:
            self.encoder.progress = None
        if result.get("truncated"):
            raise ValueError(f"运动提示超过 T5 的 128 token 上限（{result['source_token_count']}），未静默截断")
        return {
            "text_sha256": result.get("text_sha256"),
            "source_token_count": result.get("source_token_count"),
            "prompt_compaction": self.last_prompt_compaction,
        }

    def generate(
        self,
        prompt: str,
        reference_image: Any = None,
        width: int = 512,
        height: int = 320,
        num_frames: int = 9,
        frame_rate: int = 8,
        num_inference_steps: int = 8,
        seed: int = 42,
        negative_prompt: str = "",
        guidance_scale: float = 1.0,
        progress: Callable[[int, int], None] | None = None,
        stage_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        import numpy as np
        import torch

        if width % 32 or height % 32 or not 256 <= width <= 768 or not 256 <= height <= 768:
            raise ValueError("LTX 宽高必须是 32 的倍数，且位于 256 到 768 之间")
        if num_frames < 1 or (num_frames - 1) % 8 or num_frames > 257:
            raise ValueError("LTX 帧数必须为 8n+1，且不超过 257")
        if num_inference_steps != 8:
            raise ValueError("LTX 0.9.8 蒸馏后端使用检查点声明的 8 步采样")
        if not 1.0 <= guidance_scale <= 10.0:
            raise ValueError("LTX 引导系数必须位于 1.0 到 10.0；蒸馏模型推荐 1.0")
        started = time.monotonic()
        if prompt != self._prepared_prompt:
            prompt = self.prepare_prompt(prompt)
        self.encoder.progress = (
            lambda current, total: stage_progress(f"T5 文本编码 {current}/{total}")
        ) if stage_progress else None
        try:
            positive = self.encoder.encode(prompt)
            if positive.get("truncated"):
                raise ValueError(f"运动提示超过 T5 的 128 token 上限（{positive['source_token_count']}），未静默截断")
            negative = self.encoder.encode(negative_prompt, allow_empty=True) if guidance_scale > 1 else None
        finally:
            self.encoder.progress = None
        if self.pipeline is None:
            if stage_progress:
                stage_progress("加载本地 LTX 视频模型")
            self.load(stage_progress)

        def on_step(_pipeline, index, _timestep, kwargs):
            if progress:
                progress(index + 1, num_inference_steps)
            return kwargs

        with _uint8_video_output(self.pipeline), _vae_decode_progress(self.pipeline, stage_progress):
            result = self.pipeline(
                image=reference_image,
                prompt_embeds=positive["embeddings"].to(self.dtype),
                prompt_attention_mask=positive["attention_mask"],
                negative_prompt_embeds=negative["embeddings"].to(self.dtype) if negative else None,
                negative_prompt_attention_mask=negative["attention_mask"] if negative else None,
                width=width, height=height, num_frames=num_frames, frame_rate=frame_rate,
                num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
                decode_timestep=0.05, decode_noise_scale=0.025,
                generator=torch.Generator(device=self.device).manual_seed(seed),
                output_type="np", return_dict=True,
                callback_on_step_end=on_step,
            )
        frames = result.frames[0]
        if isinstance(frames, np.ndarray) and np.issubdtype(frames.dtype, np.floating):
            frames = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
        frames = self.pixel_art.process_frames(frames)
        if not isinstance(frames, np.ndarray) or frames.shape != (num_frames, height, width, 3):
            raise ValueError(f"LTX 返回的视频帧形状不正确：{getattr(frames, 'shape', None)}")
        if frames.dtype != np.uint8:
            raise ValueError(f"LTX 返回的视频像素类型不正确：{frames.dtype}")
        if stage_progress:
            stage_progress("原生视频帧生成完成")
        return {
            "frames": frames, "fps": frame_rate, "width": width, "height": height,
            "steps": num_inference_steps, "seed": seed, "guidance_scale": guidance_scale,
            "backend": "ltx_image_to_video", "native_motion": True,
            "encoder": "layer_streaming_t5_encoder", "offload_mode": self.offload_mode,
            "compute_dtype": str(self.dtype), "conditioned_on_reference": reference_image is not None,
            "prompt_compaction": self.last_prompt_compaction,
            "style": self.pixel_art.status(),
            "elapsed_seconds": time.monotonic() - started,
        }

    def status(self) -> dict[str, Any]:
        return {
            "state": self._state.value, "backend": "ltx_image_to_video",
            "directory": str(self.directory), "checkpoint_path": str(self.checkpoint_path),
            "offload_mode": self.offload_mode,
            "encoder": self.encoder.status(),
            "license": "LTXV Open Weights License 0.X (2025-04-15), see bundled license",
            "pipeline_loaded": self.pipeline is not None, "compute_dtype": str(self.dtype),
            "vae_source": "same_checkpoint_with_timestep_conditioning",
            "scheduler": "ltx_0.9.8_distilled_fixed_8_steps",
            "prompt_compactor": self.prompt_compactor is not None,
            "last_prompt_compaction": self.last_prompt_compaction,
        }

    def unload(self) -> None:
        pipeline = self.pipeline
        self.pipeline = None
        if pipeline is not None:
            if hasattr(pipeline, "remove_all_hooks"):
                pipeline.remove_all_hooks()
            if hasattr(pipeline, "to"):
                try:
                    pipeline.to("cpu")
                except (RuntimeError, MemoryError):
                    pass
            del pipeline
        self.encoder.close()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                except RuntimeError:
                    pass
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    pass
        except ImportError:
            pass
        self._state = ModelState.UNLOADED
