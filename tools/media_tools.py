from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from agent.types import ToolResult
from multimodal.audio import WhisperTranscriber
from multimodal.hub import SpecialistModelHub
from multimodal.long_text import LongTextProcessor
from multimodal.narrative import NarrativeWriter
from multimodal.narrative_audio import NarrativeAudioProducer
from multimodal.studio import MediaStudio
from multimodal.vision import QwenVisionAnalyzer
from tools.base import BaseTool, ToolContext
from tools.security import PathPolicy


class MediaToolBase(BaseTool):
    def __init__(self, policy: PathPolicy) -> None:
        super().__init__()
        self.policy = policy

    def input_path(self, arguments: dict, suffixes: set[str]) -> Path:
        path = self.policy.resolve(self.required_string(arguments, "path"), must_exist=True)
        if path.suffix.casefold() not in suffixes:
            raise ValueError(f"不支持的媒体格式：{path.suffix}")
        if not path.is_file():
            raise ValueError("媒体路径不是文件")
        return path

    def output_path(self, arguments: dict, key: str, default: str, suffix: str, context: ToolContext) -> Path:
        path = self.policy.resolve(arguments.get(key, default))
        if path.suffix.casefold() != suffix:
            raise ValueError(f"输出文件必须使用 {suffix} 后缀")
        if path.exists() and not context.request_confirmation(f"确认覆盖生成文件 {path.name}？"):
            raise PermissionError("用户未确认覆盖生成文件")
        return path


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
        result = processor.summarize(text, arguments.get("instruction", "总结全文"))
        result["source"] = source
        result["formatted"] = result["summary"]
        return ToolResult.ok(result)


class NarrativeWriteTool(MediaToolBase):
    name = "narrative_write"
    description = "按剧本圣经和分场卡生成中英文长文本及一致性记录"

    def __init__(self, policy: PathPolicy, model_provider: Callable) -> None:
        super().__init__(policy)
        self.model_provider = model_provider

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        prompt = self.required_string(arguments, "prompt")
        scenes = int(arguments.get("scenes", 4))
        path = self.output_path(arguments, "path", "narrative.md", ".md", context)
        result = NarrativeWriter(self.model_provider()).write(prompt, scenes, arguments.get("language"))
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

    def __init__(self, policy: PathPolicy, model_provider: Callable, studio: MediaStudio) -> None:
        super().__init__(policy)
        self.model_provider = model_provider
        self.studio = studio

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        prompt = self.required_string(arguments, "prompt")
        scenes = int(arguments.get("scenes", 4))
        path = self.output_path(arguments, "path", "audiobook.mp3", ".mp3", context)
        result = self.studio.hub.run(
            "speech_synthesis", self.studio.tts_loader,
            lambda synthesizer: NarrativeAudioProducer(
                NarrativeWriter(self.model_provider()), synthesizer
            ).produce(prompt, path, scenes, arguments.get("language")),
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
        result = self.studio.generate_image(prompt, path, int(arguments.get("steps", 12)))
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
        result = self.studio.generate_audio(text, path, float(arguments.get("speed", 1.0)))
        result["formatted"] = f"已生成 MP3 音频：{path}（{result['duration_seconds']:.2f}秒）"
        return ToolResult.ok(result)


class VideoGenerateTool(MediaToolBase):
    name = "video_generate"
    description = "使用本地分镜图像与旁白生成 H.264/AAC MP4 视频"

    def __init__(self, policy: PathPolicy, studio: MediaStudio) -> None:
        super().__init__(policy)
        self.studio = studio

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        prompt = self.required_string(arguments, "prompt")
        path = self.output_path(arguments, "path", "generated_video.mp4", ".mp4", context)
        result = self.studio.generate_video(
            prompt, path, int(arguments.get("scenes", 2)),
            float(arguments.get("seconds_per_scene", 4.0)), int(arguments.get("steps", 10)),
        )
        result["formatted"] = (
            f"已生成 MP4 视频：{path}（{result['duration_seconds']:.2f}秒，{result['scene_count']}个分镜）。"
            + result["notice"]
        )
        return ToolResult.ok(result)
