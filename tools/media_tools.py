from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

from agent.types import ToolResult
from multimodal.audio import WhisperTranscriber
from multimodal.errors import MediaGenerationError
from multimodal.hub import SpecialistModelHub
from multimodal.long_text import LongTextProcessor
from contexts.tiered import TieredContextManager
from multimodal.narrative import NarrativeWriter
from multimodal.narrative_audio import NarrativeAudioProducer
from multimodal.parameters import parse_duration, parse_positive_int
from multimodal.studio import MediaStudio
from multimodal.vision import QwenVisionAnalyzer
from tools.base import BaseTool, ToolContext
from tools.security import PathPolicy


class MediaToolBase(BaseTool):
    def __init__(self, policy: PathPolicy, output_directory: str | Path | None = None) -> None:
        super().__init__()
        self.policy = policy
        self.output_directory = Path(output_directory) if output_directory is not None else policy.workspace / "media"

    def input_path(self, arguments: dict, suffixes: set[str]) -> Path:
        path = self.policy.resolve(self.required_string(arguments, "path"), must_exist=True)
        if path.suffix.casefold() not in suffixes:
            raise ValueError(f"不支持的媒体格式：{path.suffix}")
        if not path.is_file():
            raise ValueError("媒体路径不是文件")
        return path

    def output_path(self, arguments: dict, key: str, default: str, suffix: str, context: ToolContext) -> Path:
        value = arguments.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            value = self.output_directory / default
        path = self.policy.resolve(value)
        if path.suffix.casefold() != suffix:
            raise ValueError(f"输出文件必须使用 {suffix} 后缀")
        if path.exists() and not context.request_confirmation(f"确认覆盖生成文件 {path.name}？"):
            raise PermissionError("用户未确认覆盖生成文件")
        return path

    def optional_positive_int(self, arguments: dict, key: str, default: int) -> int:
        value = arguments.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            return default
        return parse_positive_int(value, key)

    def style_options(self, arguments: dict) -> dict[str, Any]:
        result = {}
        style = arguments.get("style")
        if style is not None and not isinstance(style, str):
            raise ValueError("画风必须是文本")
        if isinstance(style, str) and style.strip():
            result["style"] = style.strip()
        for key in ("pixel_palette", "pixel_block_size"):
            if key in arguments and arguments[key] is not None and arguments[key] != "":
                result[key] = parse_positive_int(arguments[key], key)
        return result


class ImageAnalyzeTool(MediaToolBase):
    name = "image_analyze"
    description = "使用本地 Qwen2-VL 分析图像"

    def __init__(self, policy: PathPolicy, hub: SpecialistModelHub, model_path: Path) -> None:
        super().__init__(policy)
        self.hub = hub
        self.model_path = model_path

    def validate(self, arguments: dict) -> None:
        super().validate(arguments)
        self.required_string(arguments, "path")

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        path = self.input_path(arguments, {".png", ".jpg", ".jpeg", ".webp", ".bmp"})
        prompt = arguments.get("prompt", "请详细、客观地描述这张图片，不要补造看不见的内容。")
        text = self.hub.run(
            "vision", lambda: QwenVisionAnalyzer(self.model_path).load(),
            lambda model: model.analyze_image(path, prompt),
        )
        return ToolResult.ok({"path": str(path), "analysis": text, "formatted": text})


class VideoAnalyzeTool(MediaToolBase):
    name = "video_analyze"
    description = "抽帧分析本地视频，不声称理解未抽样片段"

    def __init__(self, policy: PathPolicy, hub: SpecialistModelHub, model_path: Path) -> None:
        super().__init__(policy)
        self.hub = hub
        self.model_path = model_path

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        path = self.input_path(arguments, {".mp4", ".mov", ".avi", ".mkv"})
        prompt = arguments.get("prompt", "请按时间顺序描述这些视频帧及可见变化。")
        text = self.hub.run(
            "vision", lambda: QwenVisionAnalyzer(self.model_path).load(),
            lambda model: model.analyze_video(path, prompt, int(arguments.get("frames", 4))),
        )
        return ToolResult.ok({"path": str(path), "analysis": text, "formatted": text, "notice": "结果为抽帧分析"})


class AudioTranscribeTool(MediaToolBase):
    name = "audio_transcribe"
    description = "使用本地 faster-whisper 转写音频"

    def __init__(self, policy: PathPolicy, hub: SpecialistModelHub, model_path: Path) -> None:
        super().__init__(policy)
        self.hub = hub
        self.model_path = model_path

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        path = self.input_path(arguments, {".mp3", ".wav", ".m4a", ".flac", ".ogg"})
        result = self.hub.run(
            "speech_recognition", lambda: WhisperTranscriber(self.model_path).load(),
            lambda model: model.transcribe(path, arguments.get("language")),
        )
        result["formatted"] = result["text"] or "未识别到清晰语音"
        return ToolResult.ok(result)


class LongTextSummaryTool(MediaToolBase):
    name = "long_text_summary"
    description = "分段与合并总结长文本，并保留片段引用"

    def __init__(self, policy: PathPolicy, model_provider: Callable) -> None:
        super().__init__(policy)
        self.model_provider = model_provider

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        if arguments.get("path"):
            path = self.input_path(arguments, {".txt", ".md", ".json", ".jsonl"})
            if path.stat().st_size > 4_000_000:
                raise ValueError("单次长文本文件超过 4MB 限制")
            text = path.read_text(encoding="utf-8-sig")
            source = str(path)
        else:
            text = self.required_string(arguments, "text")
            source = "inline"
        processor = LongTextProcessor(self.model_provider())
        report = lambda message: (context.check_active(), context.notify(message))
        result = processor.summarize(text, arguments.get("instruction", "总结全文"), progress=report)
        result["source"] = source
        result["formatted"] = result["summary"]
        return ToolResult.ok(result)


class NarrativeWriteTool(MediaToolBase):
    name = "narrative_write"
    description = "按剧本圣经和分场卡生成中英文长文本及一致性记录"

    def __init__(self, policy: PathPolicy, model_provider: Callable, tiered_context: TieredContextManager | None = None) -> None:
        super().__init__(policy)
        self.model_provider = model_provider
        self.tiered_context = tiered_context

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        prompt = self.required_string(arguments, "prompt")
        scenes = int(arguments.get("scenes", 4))
        path = self.output_path(arguments, "path", "narrative.md", ".md", context)
        report = lambda message: (context.check_active(), context.notify(message))
        result = NarrativeWriter(self.model_provider(), tiered_context=self.tiered_context).write(
            prompt, scenes, arguments.get("language"), progress=report
        )
        path.write_text(result.text, encoding="utf-8")
        metadata_path = path.with_suffix(".plan.json")
        metadata_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return ToolResult.ok({
            "path": str(path), "metadata_path": str(metadata_path),
            "scene_count": scenes, "final_review": result.final_review,
            "text": result.text,
            "formatted": f"已按剧本圣经生成 {scenes} 场长文本：{path}",
        })


class AudioBookGenerateTool(MediaToolBase):
    name = "audio_book_generate"
    description = "按同一剧本圣经分场生成 MP3 有声书及章节文件"

    def __init__(self, policy: PathPolicy, model_provider: Callable, studio: MediaStudio, tiered_context: TieredContextManager | None = None) -> None:
        super().__init__(policy)
        self.model_provider = model_provider
        self.studio = studio
        self.tiered_context = tiered_context

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        prompt = self.required_string(arguments, "prompt")
        scenes = int(arguments.get("scenes", 4))
        path = self.output_path(arguments, "path", "audiobook.mp3", ".mp3", context)
        result = self.studio.hub.run(
            "speech_synthesis", self.studio.tts_loader,
            lambda synthesizer: NarrativeAudioProducer(
                NarrativeWriter(self.model_provider(), tiered_context=self.tiered_context), synthesizer,
                prosody_provider=self.studio.prosody_plan,
            ).produce(
                prompt, path, scenes, arguments.get("language"),
                progress=lambda message: (context.check_active(), context.notify(message)),
            ),
        )
        result["formatted"] = f"已生成 {scenes} 场有声书：{path}；章节：{result['chapters_path']}"
        return ToolResult.ok(result)


class ImageGenerateTool(MediaToolBase):
    name = "image_generate"
    description = "使用本地 Stable Diffusion 生成 PNG 图像"

    def __init__(self, policy: PathPolicy, studio: MediaStudio) -> None:
        super().__init__(policy)
        self.studio = studio

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        prompt = self.required_string(arguments, "prompt")
        path = self.output_path(arguments, "path", "generated_image.png", ".png", context)
        result = self.studio.generate_image(
            prompt, path, self.optional_positive_int(arguments, "steps", 24),
            progress=lambda message: (context.check_active(), context.notify(message)),
            width=parse_positive_int(arguments["width"], "图像宽度") if arguments.get("width") is not None and str(arguments["width"]).strip() else None,
            height=parse_positive_int(arguments["height"], "图像高度") if arguments.get("height") is not None and str(arguments["height"]).strip() else None,
            seed=int(arguments["seed"]) if arguments.get("seed") is not None and str(arguments["seed"]).strip() else 42,
            **self.style_options(arguments),
        )
        result["formatted"] = f"已生成 PNG 图像：{path}"
        return ToolResult.ok(result)


class AudioGenerateTool(MediaToolBase):
    name = "audio_generate"
    description = "使用本地 MeloTTS 生成 MP3 音频，长文本自动分段"

    def __init__(self, policy: PathPolicy, studio: MediaStudio) -> None:
        super().__init__(policy)
        self.studio = studio

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        text = self.required_string(arguments, "text")
        path = self.output_path(arguments, "path", "generated_audio.mp3", ".mp3", context)
        speed = arguments.get("speed", 1.0)
        if isinstance(speed, bool) or not math.isfinite(float(speed)) or not 0.2 <= float(speed) <= 3.0:
            raise ValueError("语速必须位于 0.2 到 3.0 之间")
        result = self.studio.generate_audio(
            text, path, float(speed),
            progress=lambda message: (context.check_active(), context.notify(message)),
        )
        result["formatted"] = f"已生成 MP3 音频：{path}（{result['duration_seconds']:.2f}秒）"
        return ToolResult.ok(result)


class VideoGenerateTool(MediaToolBase):
    name = "video_generate"
    description = "选择本地分镜合成或原生 LTX 图生视频，输出 H.264/AAC MP4"

    def __init__(
        self, policy: PathPolicy, studio: MediaStudio, default_backend: str = "storyboard",
        native_num_frames: int = 9, native_fps: int = 8,
        output_fps: int = 24, interpolation_backend: str = "ffmpeg_mci",
    ) -> None:
        super().__init__(policy)
        self.studio = studio
        self.default_backend = default_backend
        self.native_num_frames = native_num_frames
        self.native_fps = native_fps
        self.output_fps = output_fps
        self.interpolation_backend = interpolation_backend

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        prompt = self.required_string(arguments, "prompt")
        backend = arguments.get("backend") or self.default_backend
        path = self.output_path(arguments, "path", "generated_video.mp4", ".mp4", context)
        duration_value = arguments.get("duration")
        total_duration = parse_duration(duration_value, "视频总时长") if duration_value is not None and str(duration_value).strip() else None
        scene_count = (
            self.optional_positive_int(arguments, "scenes", 0)
            if arguments.get("scenes") is not None and str(arguments["scenes"]).strip() else self.studio.recommended_scene_count(prompt, total_duration, backend)
        )
        if arguments.get("seconds_per_scene") is not None and str(arguments["seconds_per_scene"]).strip():
            seconds = parse_duration(arguments["seconds_per_scene"], "分场时长", 0.2, 60.0)
        elif total_duration is not None:
            seconds = total_duration / scene_count
        else:
            seconds = self.native_num_frames / self.native_fps if backend == "native_ltx" else 4.0
        if total_duration is not None:
            arguments["duration"] = total_duration
        narration = arguments.get("narration")
        if narration is not None and (not isinstance(narration, str) or not narration.strip()):
            raise ValueError("明确指定的旁白必须是非空文本")
        narration_requested = arguments.get("narration_requested")
        if narration_requested is not None and not isinstance(narration_requested, bool):
            raise ValueError("narration_requested 必须是布尔值")
        output_fps = self.output_fps if arguments.get("output_fps") is None or (isinstance(arguments.get("output_fps"), str) and not arguments["output_fps"].strip()) else int(arguments["output_fps"])
        if isinstance(arguments.get("output_fps"), bool) or not 0 <= output_fps <= 60:
            raise ValueError("输出帧率必须位于 0 到 60，0 表示关闭插帧")
        interpolation = str(arguments.get("interpolation") or self.interpolation_backend)
        if interpolation not in {"none", "ffmpeg_mci"}:
            raise MediaGenerationError(
                "MEDIA_PARAMETER_INVALID", "当前仅支持 none 或 ffmpeg_mci；未部署 RIFE 神经插帧", "video_interpolation",
            )
        width = parse_positive_int(arguments["width"], "视频宽度") if arguments.get("width") is not None and str(arguments["width"]).strip() else None
        height = parse_positive_int(arguments["height"], "视频高度") if arguments.get("height") is not None and str(arguments["height"]).strip() else None
        native_fps = self.optional_positive_int(arguments, "fps", self.native_fps)
        if backend == "native_ltx":
            result = self.studio.generate_drama(
                prompt, path, scene_count, seconds,
                self.optional_positive_int(arguments, "steps", 24),
                progress=lambda message: (context.check_active(), context.notify(message)),
                task_id=context.metadata.get("task_id"), narration=narration,
                width=width, height=height, fps=native_fps,
                sync_mode=str(arguments.get("sync_mode") or "stretch"),
                target_duration=total_duration,
                narration_requested=narration_requested,
                **self.style_options(arguments),
            )
        elif backend == "storyboard":
            result = self.studio.generate_video(
                prompt, path, scene_count, seconds,
                self.optional_positive_int(arguments, "steps", 24),
                progress=lambda message: (context.check_active(), context.notify(message)),
                task_id=context.metadata.get("task_id"), narration=narration,
                width=width, height=height, fps=output_fps or 24, target_duration=total_duration,
                narration_requested=narration_requested,
            )
        else:
            raise MediaGenerationError("MEDIA_PARAMETER_INVALID", f"不支持的视频后端：{backend}", "video_backend")
        result["backend"] = backend
        if interpolation != "none" and output_fps > 0:
            from multimodal.encoder import MediaEncoder
            native_fps = result.get("fps")
            try:
                preserve_pixels = result.get("style_name")
                if preserve_pixels is None:
                    preserve_pixels = getattr(getattr(self.studio, "pixel_art", None), "enabled", False)
                else:
                    preserve_pixels = preserve_pixels == "pixel_art"
                result.update(MediaEncoder.interpolate_mp4(path, output_fps, preserve_pixels=preserve_pixels))
                result["native_fps"] = native_fps
            except (OSError, ValueError, RuntimeError) as exc:
                result["postprocess_warning"] = f"插帧未完成，保留已生成的原生视频：{exc}"
                result["notice"] += result["postprocess_warning"]
        result["formatted"] = (
            f"已生成 MP4 视频：{path}（{result['duration_seconds']:.2f}秒，{result['scene_count']}个分镜）。"
            + result["notice"]
        )
        return ToolResult.ok(result)
