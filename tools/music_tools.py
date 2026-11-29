from __future__ import annotations

from pathlib import Path

from agent.types import ToolResult
from multimodal.audio import WhisperTranscriber
from multimodal.music import MusicAnalyzer
from multimodal.parameters import parse_duration, parse_positive_int
from multimodal.studio import MediaStudio
from tools.base import ToolContext
from tools.media_tools import MediaToolBase


class MusicAnalyzeTool(MediaToolBase):
    name = "music_analyze"
    description = "使用本地声学特征、CLAP 嵌入与可选 Whisper 分析音乐，不将候选风格当成事实"

    def __init__(self, policy, hub, model_path: Path, whisper_path: Path, embedding_directory: Path) -> None:
        super().__init__(policy)
        self.hub = hub
        self.model_path = model_path
        self.whisper_path = whisper_path
        self.embedding_directory = embedding_directory

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        path = self.input_path(arguments, {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".mp4"})
        labels = arguments.get("labels")
        if isinstance(labels, str):
            labels = [item.strip() for item in labels.split(",") if item.strip()]
        result = MusicAnalyzer(self.hub, self.model_path, self.embedding_directory).analyze(path, labels)
        if not isinstance(arguments.get("transcribe", False), bool):
            raise ValueError("transcribe 必须是布尔值")
        if arguments.get("transcribe", False):
            transcription = self.hub.run(
                "speech_recognition", lambda: WhisperTranscriber(self.whisper_path).load(),
                lambda model: model.transcribe(path, arguments.get("language")),
            )
            result["transcription"] = transcription
        features = result["features"]
        tempo = features.get("tempo_bpm")
        key = features.get("key_candidate")
        semantic = result["semantic"]
        summary = f"时长 {features['duration_seconds']:.2f} 秒"
        if tempo is not None:
            summary += f"；节拍约 {tempo:.1f} BPM"
        if key:
            summary += f"；调式候选 {key['name']}（相关性 {key['correlation']:.3f}）"
        if semantic.get("genre_candidates"):
            summary += f"；CLAP 首选 {semantic['genre_candidates'][0]['label']}"
        else:
            summary += "；未启用 CLAP 语义分析，仅提供声学特征"
        summary += "。均为辅助分析，不是确定鉴定"
        result["formatted"] = summary
        return ToolResult.ok(result)


class MusicGenerateTool(MediaToolBase):
    name = "music_generate"
    description = "生成真实 MP3 配乐；区分本地神经音频模型与明确标注的程序化合成"

    def __init__(self, policy, studio: MediaStudio) -> None:
        super().__init__(policy)
        self.studio = studio

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        prompt = self.required_string(arguments, "prompt")
        path = self.output_path(arguments, "path", "generated_music.mp3", ".mp3", context)
        duration = arguments.get("duration", arguments.get("seconds", 10.0))
        if isinstance(duration, bool):
            raise ValueError("音乐时长必须是有限正数")
        duration = parse_duration(duration, "音乐时长", 0.5, 300.0)
        backend = str(arguments.get("backend", "auto"))
        result = self.studio.generate_music(
            prompt, path, duration, backend,
            parse_positive_int(arguments.get("steps", 100), "音频采样步数"),
            int(arguments.get("seed", 42)),
            progress=lambda message: (context.check_active(), context.notify(message)),
            task_id=context.metadata.get("task_id"),
        )
        result["formatted"] = f"已生成 MP3：{path}；后端：{result['backend']}。{result['notice']}"
        return ToolResult.ok(result)


class SongGenerateTool(MediaToolBase):
    name = "song_generate"
    description = "歌词经本地 TTS 和音高时间重塑，与分轨合成乐器混音生成 MP3，不冒充专用歌声模型"

    def __init__(self, policy, studio: MediaStudio) -> None:
        super().__init__(policy)
        self.studio = studio

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        prompt = self.required_string(arguments, "prompt")
        lyrics = arguments.get("lyrics")
        if lyrics is not None and (not isinstance(lyrics, str) or not lyrics.strip()):
            raise ValueError("明确指定的歌词必须是非空文本")
        path = self.output_path(arguments, "path", "generated_song.mp3", ".mp3", context)
        result = self.studio.generate_song(
            prompt, path, lyrics=lyrics,
            progress=lambda message: (context.check_active(), context.notify(message)),
            task_id=context.metadata.get("task_id"),
        )
        result["formatted"] = f"已生成混合人声与合成音乐 MP3：{path}。{result['notice']}"
        return ToolResult.ok(result)
