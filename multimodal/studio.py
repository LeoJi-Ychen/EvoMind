from __future__ import annotations

import json
import math
import re
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from agent.utils import local_timestamp
from models.generative import BaseGenerativeModel, GenerationRequest
from multimodal.audio import MeloTTSSynthesizer
from multimodal.continuity import TemporalContinuityController
from multimodal.drama import DramaPlan, DramaProducer, DramaScene
from multimodal.encoder import MediaEncoder
from multimodal.errors import MediaGenerationError
from multimodal.hub import SpecialistModelHub
from multimodal.imagegen import StableDiffusionImageGenerator, StableDiffusionImg2ImgGenerator, clip_prompt
from multimodal.language import matches_language, target_language
from multimodal.music_generation import StableAudioGenerator
from multimodal.native_video import NativeVideoBackend
from multimodal.pixelart import PixelArtProcessor
from multimodal.prompt import StructuredMediaParser
from multimodal.soundtrack import SoundtrackComposer
from multimodal.singing import TextToSongProducer
from multimodal.style import normalize_style_name
from multimodal.timeline import TimelineMixer
from multimodal.validation import evaluate_subject_analysis, is_chicken_prompt


class MediaStudio:
    def __init__(
        self,
        hub: SpecialistModelHub,
        model_provider: Callable[[], BaseGenerativeModel],
        image_model_path: str | Path,
        tts_model_path: str | Path,
        continuity_strength: float = 0.35,
        transition_frames: int = 6,
        data_directory: str | Path = "data/media",
        temp_directory: str | Path | None = None,
        keep_raw_outputs: bool = True,
        coordinator: Any = None,
        vision_model_path: str | Path | None = None,
        native_backend: NativeVideoBackend | None = None,
        native_steps: int = 8,
        native_width: int = 768,
        native_height: int = 448,
        native_fps: int = 8,
        music_model_path: str | Path | None = None,
        style: str = "pixel_art",
        pixel_palette: int = 24,
        pixel_block_size: int = 4,
    ) -> None:
        self.hub = hub
        self.default_style = style
        self._requested_style = style
        self.pixel_art = PixelArtProcessor(style == "pixel_art", pixel_palette, pixel_block_size)
        self.model_provider = model_provider
        self.image_model_path = Path(image_model_path)
        self.tts_model_path = Path(tts_model_path)
        self.continuity_strength = continuity_strength
        self.transition_frames = transition_frames
        self.continuity = TemporalContinuityController()
        self.data_directory = Path(data_directory)
        self.keep_raw_outputs = keep_raw_outputs
        self.coordinator = coordinator
        self.vision_model_path = Path(vision_model_path) if vision_model_path is not None else None
        self.native_backend = native_backend
        self.native_steps = native_steps
        self.native_width = native_width
        self.native_height = native_height
        self.native_fps = native_fps
        self.music_generator = StableAudioGenerator(music_model_path) if music_model_path else None
        self._subject_validation: list[dict[str, Any]] = []
        self._task_lock = threading.RLock()
        self._current_task_id: str | None = None
        self._planning_warnings: list[str] = []
        if temp_directory is not None:
            MediaEncoder.configure_temp_root(temp_directory)

    @contextmanager
    def _style_context(self, style: str | None, palette: int | None = None, block_size: int | None = None):
        previous = self.pixel_art
        previous_requested = self._requested_style
        previous_native = getattr(self.native_backend, "pixel_art", None) if self.native_backend else None
        self._requested_style = normalize_style_name(style) or self.default_style
        self.pixel_art = PixelArtProcessor(
            self._requested_style == "pixel_art",
            palette or previous.palette, block_size or previous.block_size,
        )
        if self.native_backend is not None:
            self.native_backend.pixel_art = self.pixel_art
        try:
            yield
        finally:
            self.pixel_art = previous
            self._requested_style = previous_requested
            if self.native_backend is not None and previous_native is not None:
                self.native_backend.pixel_art = previous_native

    def _style_prompt(self, prompt: str) -> str:
        if self._requested_style == "pixel_art":
            return self.pixel_art.prompt(prompt)
        if self._requested_style == "natural":
            return prompt
        return f"{self._requested_style}. {prompt}"

    def _record_raw(self, stage: str, content: str, task_id: str | None = None) -> None:
        if not self.keep_raw_outputs:
            return
        identifier = re.sub(r"[^A-Za-z0-9_-]", "_", task_id or self._current_task_id or uuid.uuid4().hex[:12])
        directory = self.data_directory / identifier
        directory.mkdir(parents=True, exist_ok=True)
        record = {
            "created_at": local_timestamp(), "stage": stage,
            "content": content[:20_000], "truncated": len(content) > 20_000,
        }
        (directory / f"{stage}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    def _english_prompt(self, text: str, stage: str) -> str:
        text = StructuredMediaParser.prompt_text(text)
        if not re.search(r"[\u4e00-\u9fff]", text):
            return text
        response = self.model_provider().generate(GenerationRequest(
            prompt=f"Translate this visual description into concise natural English only. Preserve all subjects, numbers, clothing and actions: {text}",
            system_prompt="You are an English-only visual translator. Output plain English only, never JSON or Chinese.",
            max_tokens=220, temperature=0.0, seed=43,
            metadata={"purpose": "media_english_translation", "stage": stage},
        ))
        translated = StructuredMediaParser.prompt_text(response.text.strip())
        if not translated or re.search(r"[\u4e00-\u9fff]", translated):
            raise MediaGenerationError(
                "PROMPT_LANGUAGE_ERROR",
                "本地模型未能将视觉描述转换为英文。请重试，或补充英文提示；未将不完整提示送入图像模型",
                stage,
            )
        return translated

    @staticmethod
    def is_dance_prompt(prompt: str) -> bool:
        return any(token in prompt.casefold() for token in ("舞蹈", "跳舞", "起舞", "dance", "dancing", "ballet", "choreograph"))

    @classmethod
    def is_human_prompt(cls, prompt: str) -> bool:
        return cls.is_dance_prompt(prompt) or any(token in prompt.casefold() for token in (
            "人物", "美女", "女性", "女人", "女孩", "男人", "男孩", "舞者", "woman", "female",
            "girl", "man", "person", "people", "human", "portrait", "dancer", "beauty",
        ))

    @staticmethod
    def _group_subject(prompt: str) -> bool:
        return any(token in prompt.casefold() for token in ("两个", "两位", "双人", "两人", "群舞", "人群", "多个", "多人", "two", "couple", "group", "ensemble", "dancers"))

    @classmethod
    def _subject_constraints(cls, prompt: str) -> str:
        lowered = prompt.casefold()
        if is_chicken_prompt(prompt):
            count = "exactly two " if any(token in lowered for token in ("two", "两只", "二只", "2只")) else ""
            return f"{count}anthropomorphic chicken birds with visible beaks, feathered wings and bird feet, no humans"
        if cls.is_dance_prompt(prompt):
            subject = "two adult dancers" if cls._group_subject(prompt) else "exactly one adult woman"
            return f"{subject}, full-body elegant dance pose, both feet visible, natural anatomy, coordinated arms and legs, non-revealing dancewear, centered composition with generous margin around the entire body"
        if cls.is_human_prompt(prompt):
            if cls._group_subject(prompt):
                return "distinct people with natural anatomy, coherent faces and hands, no merged bodies"
            return "exactly one adult person, natural anatomy, clear face, coherent hands and feet"
        return ""

    @classmethod
    def recommended_scene_count(cls, prompt: str, duration: float | None, backend: str) -> int:
        if duration is None:
            return 2
        seconds_per_scene = 2.0 if backend == "native_ltx" and cls.is_dance_prompt(prompt) else 5.0
        return min(12, max(1, math.ceil(duration / seconds_per_scene)))

    @staticmethod
    def _split_duration(seconds: float, count: int) -> list[float]:
        if not math.isfinite(seconds) or seconds <= 0 or count < 1:
            raise ValueError("总时长和分场数必须为正数")
        each = seconds / count
        return [each] * (count - 1) + [seconds - each * (count - 1)]

    @staticmethod
    def _scene_frame_counts(seconds_per_scene: float, count: int, fps: int, target_duration: float | None) -> list[int]:
        raw = seconds_per_scene * fps
        base = max(9, ((round(raw) - 1) // 8) * 8 + 1)
        counts = [base] * count
        target = round((target_duration if target_duration is not None else seconds_per_scene * count) * fps)
        for _ in range(count * 33):
            total = sum(counts)
            if abs(total - target) <= 4:
                break
            if total < target:
                index = min(range(count), key=lambda item: (counts[item], item))
                counts[index] += 8
                continue
            candidates = [index for index, value in enumerate(counts) if value > 9]
            if not candidates:
                break
            index = max(candidates, key=lambda item: (counts[item], -item))
            counts[index] -= 8
        return counts

    def _negative_prompt(self, prompt: str) -> str:
        negative = "text, watermark, logo, blurry, low quality, deformed, bad anatomy" + self.pixel_art.negative_prompt()
        if is_chicken_prompt(prompt):
            negative += ", human, person, human face, human body, human hands, realistic people"
        elif self.is_human_prompt(prompt):
            negative += ", extra limbs, extra fingers, missing fingers, fused fingers, distorted face, extra heads, bad hands, cropped body, out of frame"
            if not self._group_subject(prompt):
                negative += ", duplicate person, multiple people"
        else:
            negative += ", people, person, human, portrait, face"
        return negative

    def _check_subject(self, path: Path, prompt: str, attempt: int = 1) -> dict[str, Any]:
        chicken = is_chicken_prompt(prompt)
        human = self.is_human_prompt(prompt)
        if self.hub.active_name == "native_video" and (chicken or human):
            return {"status": "deferred", "scope": "after_native_model_unload"}
        if not chicken and not human:
            return {"status": "not_required"}
        if self.vision_model_path is None:
            return {"status": "not_evaluated"}
        video = path.suffix.casefold() == ".mp4"
        try:
            from multimodal.vision import QwenVisionAnalyzer
            if chicken:
                question = "Describe visible animals and people objectively. If chicken birds are visible, start with 'chickens'. If none, start with 'no chicken'. Do not guess."
            elif self.is_dance_prompt(prompt):
                question = "Count visible adult humans. Start with 'one person', 'multiple people' or 'no person'. Then state whether the full body and both feet are visible. Mention only clearly visible extra limbs or body merging; do not guess."
            else:
                question = "Count visible humans objectively. Start with 'one person', 'multiple people' or 'no person'. Mention clear anatomy problems only when visible; do not guess."
            if self.pixel_art.enabled and not chicken:
                question = "This is pixel art with large color blocks and simplified humanoid figures, not a photograph. Count distinct humanoid characters even when faces and hands are simplified. " + question
            if video:
                question = "These are chronological frames from one scene. For EACH frame, answer the following without guessing or copying an earlier frame: " + question

            def analyze(model):
                if video:
                    return model.analyze_scene(path, question, frame_count=3)
                return model.analyze_image(path, question)

            analysis = self.hub.run(
                "vision", lambda: QwenVisionAnalyzer(self.vision_model_path, max_tokens=192 if video else 96).load(),
                analyze,
            )
            result = evaluate_subject_analysis(analysis, chicken, self._group_subject(prompt))
            result["evidence"] = {"kind": "scene_multiframe" if video else "single_frame", "frame_count": 3 if video else 1}
        except Exception as exc:
            result = {"status": "review", "error": str(exc), "scope": "vision_check_unavailable"}
        self._subject_validation.append({"path": str(path), "attempt": attempt, **result})
        return result

    @staticmethod
    def _soundtrack_metadata(soundtrack: dict[str, Any] | None) -> dict[str, Any]:
        if not soundtrack:
            return {"enabled": False, "notice": "用户未要求配乐或音效"}
        return {"enabled": True, **{key: value for key, value in soundtrack.items() if key != "samples"}}

    def generate_image(
        self, prompt: str, destination: Path, steps: int = 24, progress: Callable[[str], None] | None = None,
        width: int | None = None, height: int | None = None, seed: int = 42,
        style: str | None = None, pixel_palette: int | None = None, pixel_block_size: int | None = None,
    ) -> dict:
        width = width or (768 if self.is_dance_prompt(prompt) else 512)
        height = height or (448 if self.is_dance_prompt(prompt) else 512)
        with self._task_lock, self._style_context(style, pixel_palette, pixel_block_size):
            self._current_task_id = uuid.uuid4().hex[:12]
            shot = self.coordinator.shot_plan(prompt) if self.coordinator else {"label": "unknown", "guide": ""}
            if progress:
                progress("优化本地图像生成提示词")
            optimized = self.model_provider().generate(GenerationRequest(
                prompt=f"Rewrite this idea as a concise English Stable Diffusion prompt. Include subject, composition, light and style: {prompt}\n{shot.get('guide', '')}",
                system_prompt=(
                    "You are EvoMind's visual prompt optimizer. Output at most 60 plain English words, never JSON or Chinese. "
                    "Preserve the exact subject, count, action, age group and setting. For a dancer require one adult, "
                    "full-body stage framing, visible feet, natural anatomy and non-revealing dancewear. "
                    "For an abstract singularity use a glowing black hole with a bright accretion ring."
                ),
                max_tokens=180, temperature=0.0, seed=42,
                metadata={"purpose": "image_prompt_optimization"},
            )).text.strip()
            self._record_raw("image_prompt_optimization", optimized)
            optimized = self._english_prompt(optimized, "image_prompt_optimization")
            if self.is_human_prompt(prompt):
                optimized = f"{self._subject_constraints(prompt)}. {optimized}"
            optimized = self._style_prompt(optimized)
            negative = self._negative_prompt(prompt)
            if progress:
                progress(f"本地扩散模型生成图像（{steps} 步）")
            result = self.hub.run(
                "image_generation", lambda: StableDiffusionImageGenerator(self.image_model_path, pixel_art=self.pixel_art).load(),
                lambda model: model.generate(
                    optimized, destination, steps=steps, negative_prompt=negative,
                    width=width, height=height, guidance=7.5, seed=seed,
                ),
            )
            validation = self._check_subject(destination, prompt)
            if validation["status"] == "failed":
                if progress:
                    progress("主体检查未通过，使用新随机种子进行一次有界重试")
                result = self.hub.run(
                    "image_generation", lambda: StableDiffusionImageGenerator(self.image_model_path, pixel_art=self.pixel_art).load(),
                    lambda model: model.generate(
                        optimized, destination, steps=steps, negative_prompt=negative,
                        width=width, height=height, guidance=7.5, seed=seed + 101,
                    ),
                )
                validation = self._check_subject(destination, prompt, attempt=2)
            if validation["status"] == "failed":
                raise MediaGenerationError(
                    "MEDIA_SUBJECT_MISMATCH", f"视觉检查未确认目标主体：{validation.get('analysis', '')[:180]}",
                    "visual_subject_validation",
                )
            result.update({
                "optimized_prompt": optimized, "negative_prompt": negative,
                "shot_plan": shot, "subject_validation": validation,
                "style_name": self._requested_style,
            })
            return result

    def tts_loader(self) -> MeloTTSSynthesizer:
        return MeloTTSSynthesizer(self.tts_model_path).load()

    def prosody_plan(self, text: str) -> dict[str, Any]:
        if self.coordinator:
            return self.coordinator.prosody_plan(text)
        return {"label": "default", "speed": 1.0, "pause_seconds": 0.18, "backend": "default_tts"}

    def generate_audio(
        self, text: str, destination: Path, speed: float = 1.0,
        progress: Callable[[str], None] | None = None, prosody: dict[str, Any] | None = None,
    ) -> dict:
        with self._task_lock:
            self._current_task_id = uuid.uuid4().hex[:12]
            plan = prosody or self.prosody_plan(text)
            actual_speed = float(speed) * float(plan.get("speed", 1.0))
            if not 0.2 <= actual_speed <= 3.0:
                raise MediaGenerationError("MEDIA_PARAMETER_INVALID", f"语速 {actual_speed} 超出 0.2 到 3.0 的安全范围", "audio_prosody")
            if progress:
                progress(f"本地语音合成并编码 MP3（{plan.get('label', 'default')}）")

            def produce(model: MeloTTSSynthesizer) -> dict:
                samples, rate = model.synthesize(
                    text, actual_speed, pause_seconds=float(plan.get("pause_seconds", 0.18)),
                    progress=(lambda index, total: progress(f"语音合成片段 {index}/{total}")) if progress else None,
                )
                return MediaEncoder.write_mp3(samples, rate, destination)

            result = self.hub.run("speech_synthesis", self.tts_loader, produce)
            result["prosody_plan"] = plan
            return result

    def generate_song(
        self, prompt: str, destination: Path, lyrics: str | None = None,
        backend: str = "hybrid", progress: Callable[[str], None] | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        if backend != "hybrid":
            raise MediaGenerationError(
                "MUSIC_GENERATION_UNAVAILABLE",
                "当前没有完整的专用神经歌声模型；可使用 hybrid 的 TTS 音高时间重塑与合成乐器方案",
                "singing_backend",
            )
        with self._task_lock:
            self._current_task_id = task_id or uuid.uuid4().hex[:12]
            if lyrics is None:
                response = self.model_provider().generate(GenerationRequest(
                    prompt=f"Create two short singable lyric lines in the same language as this topic, output lyrics only without titles or explanations: {prompt}",
                    system_prompt="You write concise, natural lyrics for local singing synthesis. Output only two short lyric lines.",
                    max_tokens=140, temperature=0.4, seed=72,
                    metadata={"purpose": "song_lyrics"},
                ))
                lyrics = StructuredMediaParser.narration_text(response.text)
            if not isinstance(lyrics, str) or not lyrics.strip():
                raise MediaGenerationError("SONG_LYRICS_EMPTY", "没有可用于演唱的歌词文本", "song_lyrics")
            lyrics = lyrics.strip()
            self._record_raw("song_lyrics", lyrics)
            output_directory = destination.parent / destination.stem
            output_directory.mkdir(parents=True, exist_ok=True)
            lyrics_path = output_directory / "lyrics.txt"
            lyrics_path.write_text(lyrics, encoding="utf-8")

            def produce(model: MeloTTSSynthesizer):
                if progress:
                    progress("文本转语音、旋律与音高时间重塑")
                producer = TextToSongProducer(model)
                samples, rate, vocal_score = producer.render(
                    lyrics,
                    progress=(lambda index, total: progress(f"人声片段 {index}/{total}")) if progress else None,
                )
                vocal_path = output_directory / "vocals.mp3"
                MediaEncoder.write_mp3(samples, rate, vocal_path)
                vocal_score_path = output_directory / "vocal_score.json"
                vocal_score_path.write_text(json.dumps(vocal_score, ensure_ascii=False, indent=2), encoding="utf-8")
                composition = SoundtrackComposer.compose(
                    f"music 配乐 歌曲 {prompt}", vocal_score["duration_seconds"],
                    output_directory=output_directory,
                )
                media = MediaEncoder.mix_audio(
                    vocal_path, destination, composition, vocal_score["duration_seconds"],
                )
                return {
                    **media, "backend": "hybrid_tts_score",
                    "production": "text_tts_pitch_time_and_multitrack_instruments",
                    "lyrics": lyrics, "lyrics_path": str(lyrics_path),
                    "vocal_score": vocal_score, "vocal_score_path": str(vocal_score_path),
                    "score_path": composition["score_path"],
                    "stems": [*composition["stems"], {"role": "vocal", "path": str(vocal_path)}],
                    "neural_singing_model_used": False,
                    "notice": "歌词经本地 TTS、音高与时间重塑后与分轨合成乐器混音；不是专用神经歌声模型或自然人声录音。",
                }

            return self.hub.run("speech_synthesis", self.tts_loader, produce)

    def generate_music(
        self, prompt: str, destination: Path, duration_seconds: float = 10.0,
        backend: str = "auto", steps: int = 100, seed: int = 42,
        progress: Callable[[str], None] | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        if backend not in {"auto", "neural", "procedural"}:
            raise MediaGenerationError("MEDIA_PARAMETER_INVALID", "音乐后端必须是 auto、neural 或 procedural", "music_backend")
        if not 0.5 <= duration_seconds <= 300 or not math.isfinite(duration_seconds):
            raise MediaGenerationError("MEDIA_PARAMETER_INVALID", "音乐时长必须位于 0.5 到 300 秒", "music_duration")
        available = self.music_generator is not None and self.music_generator.available
        if backend == "neural" and not available:
            raise MediaGenerationError(
                "MUSIC_GENERATION_UNAVAILABLE",
                "本地 Stable Audio 权重不完整；未调用在线推理。可将 backend 设为 procedural 获得明确标注的程序化配乐",
                "music_generation",
            )
        with self._task_lock:
            self._current_task_id = task_id or uuid.uuid4().hex[:12]
            if backend == "procedural" or (backend == "auto" and not available):
                if progress:
                    progress("生成明确标注的程序化配乐（非神经网络音乐）")
                composition = SoundtrackComposer.compose(
                    f"music 配乐 {prompt}", duration_seconds,
                    output_directory=destination.parent / destination.stem,
                )
                result = MediaEncoder.write_mp3(
                    composition["samples"], composition["sample_rate"], destination,
                )
                result.update({
                    "backend": "procedural", "requested_backend": backend,
                    "production": composition["production"], "events": composition["events"],
                    "score": composition["score"], "score_path": composition["score_path"],
                    "stems": composition["stems"],
                    "notice": composition["notice"] + " 当前没有使用神经网络音乐权重。",
                })
            else:
                optimized = self._english_prompt(prompt, "music_prompt")
                self._record_raw("music_prompt", optimized)
                result = self.hub.run(
                    "music_generation", self.music_generator.load,
                    lambda model: model.generate(
                        optimized, destination, duration_seconds, steps, seed, progress,
                    ),
                )
                result["requested_backend"] = backend
                result["optimized_prompt"] = optimized
            self._record_raw("music_generation", json.dumps({
                key: value for key, value in result.items() if key != "samples"
            }, ensure_ascii=False, indent=2))
            return result

    def generate_video(
        self,
        prompt: str,
        destination: Path,
        scene_count: int = 2,
        seconds_per_scene: float = 4.0,
        image_steps: int = 24,
        progress: Callable[[str], None] | None = None,
        task_id: str | None = None,
        narration: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int = 24,
        target_duration: float | None = None,
        narration_requested: bool | None = None,
        style: str | None = None, pixel_palette: int | None = None, pixel_block_size: int | None = None,
    ) -> dict:
        width = width or (768 if self.is_dance_prompt(prompt) else self.native_width)
        height = height or (448 if self.is_dance_prompt(prompt) else self.native_height)
        with self._task_lock, self._style_context(style, pixel_palette, pixel_block_size):
            self._current_task_id = task_id or uuid.uuid4().hex[:12]
            self._planning_warnings = []
            self._subject_validation = []
            if not 1 <= scene_count <= 64 or scene_count * seconds_per_scene > 7200:
                raise MediaGenerationError("MEDIA_PARAMETER_INVALID", "视频分镜数或总时长超过限制（最多64分镜/7200秒）", "video_parameters")
            if not 0.2 <= seconds_per_scene <= 60:
                raise MediaGenerationError("MEDIA_PARAMETER_INVALID", "单个分镜时长必须位于 0.2 到 60 秒", "video_parameters")
            if not 4 <= image_steps <= 50:
                raise MediaGenerationError("MEDIA_PARAMETER_INVALID", "图像生成步数必须位于 4 到 50，正式使用建议至少 10 步", "video_parameters")
            language = target_language(prompt)
            if progress:
                progress("建立视觉设定表")
            visual_bible = self._visual_bible(prompt, language)
            narration_enabled = self._narration_requested(prompt, narration, narration_requested)
            scenes = self._storyboard_batches(
                prompt, scene_count, visual_bible, language, progress,
                narration_requested=narration_enabled,
            )
            output_directory = destination.parent / destination.stem
            output_directory.mkdir(parents=True, exist_ok=True)
            image_paths, continuity_scores = self._generate_scene_images(
                scenes, visual_bible, output_directory, image_steps, progress,
                width=width, height=height,
            )
            audio_records = self._drama_audio(
                scenes, language, narration, output_directory, progress,
                include_generated=narration_enabled,
            )
            base_durations = self._split_duration(target_duration, len(scenes)) if target_duration is not None else [seconds_per_scene] * len(scenes)
            durations = [max(base_durations[index], audio["duration_seconds"]) for index, audio in enumerate(audio_records)]
            timeline = []
            cursor = 0.0
            for index, (scene, audio) in enumerate(zip(scenes, audio_records), 1):
                timeline.append({
                    "scene_id": f"scene_{index}", "start_seconds": cursor,
                    "video_duration_seconds": durations[index - 1],
                    "audio_duration_seconds": audio["duration_seconds"],
                    "audio_path": audio["audio_path"], "speed": audio["speed"],
                })
                cursor += durations[index - 1]
            duration = sum(durations)
            soundtrack = SoundtrackComposer.compose(prompt, duration)
            if progress:
                progress("按分场时间轴混合旁白与音效")
            audio_path = TimelineMixer.mix(
                [
                    {
                        "scene_id": f"scene_{index}", "audio_path": audio["audio_path"],
                        "start_seconds": sum(durations[:index - 1]),
                    }
                    for index, audio in enumerate(audio_records, 1) if audio["audio_path"]
                ],
                output_directory / "narration.mp3", duration, soundtrack,
            )["path"]
            narration = "\n".join(audio["text"] for audio in audio_records if audio["text"])
            if progress:
                progress("合成并验证 H.264/AAC MP4")
            from PIL import Image
            images = [Image.open(path).convert("RGB") for path in image_paths]
            try:
                media = MediaEncoder.write_mp4(
                    images, destination, audio_path, durations,
                    transition_frames=[item["plan"]["frames"] for item in continuity_scores] or self.transition_frames,
                    fps=fps,
                )
            finally:
                for image in images:
                    image.close()
            media.update({
                "production": "narrated_storyboard_img2img_continuity",
                "scene_count": len(scenes), "scenes": scenes, "narration": narration,
                "source_prompt": prompt, "style_name": self._requested_style,
                "narration_language": language, "visual_bible": visual_bible,
                "continuity": {
                    "mode": "previous_frame_img2img" if len(scenes) > 1 else "single_scene",
                    "strength": self.continuity_strength,
                    "transition_frames": self.transition_frames,
                    "scores": continuity_scores,
                },
                "soundtrack": self._soundtrack_metadata(soundtrack),
                "subject_validation": self._subject_validation,
                "prosody_plan": [audio["prosody_plan"] for audio in audio_records],
                "audio_timeline": timeline,
                "planning_warnings": self._planning_warnings,
                "raw_data_directory": str(self.data_directory / self._current_task_id),
                "self_models": self.coordinator.status() if self.coordinator else {"enabled": False},
                "notice": "这是分镜图像、末帧延续与旁白合成视频，不是原生连续动态视频模型输出。",
            })
            return media

    def generate_drama(
        self,
        prompt: str,
        destination: Path,
        scene_count: int = 2,
        seconds_per_scene: float = 4.0,
        image_steps: int = 24,
        progress: Callable[[str], None] | None = None,
        task_id: str | None = None,
        narration: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        sync_mode: str = "stretch",
        target_duration: float | None = None,
        narration_requested: bool | None = None,
        style: str | None = None, pixel_palette: int | None = None, pixel_block_size: int | None = None,
    ) -> dict[str, Any]:
        if self.native_backend is None:
            raise MediaGenerationError(
                "NATIVE_VIDEO_UNAVAILABLE", "原生视频后端未启用或权重不完整，请使用 storyboard 后端", "native_video_backend",
            )
        if sync_mode != "stretch":
            raise MediaGenerationError("MEDIA_PARAMETER_INVALID", "当前支持 stretch 音画对齐模式", "audio_timeline")
        width = width or self.native_width
        height = height or self.native_height
        fps = fps or self.native_fps
        with self._task_lock, self._style_context(style, pixel_palette, pixel_block_size):
            self._current_task_id = task_id or uuid.uuid4().hex[:12]
            self._planning_warnings = []
            self._subject_validation = []
            if not 1 <= scene_count <= 64 or not 0.2 <= seconds_per_scene <= 60:
                raise MediaGenerationError("MEDIA_PARAMETER_INVALID", "短剧分场数量或单段时长超出限制", "drama_parameters")
            if not 4 <= image_steps <= 50:
                raise MediaGenerationError("MEDIA_PARAMETER_INVALID", "首帧生成步数必须位于 4 到 50", "drama_parameters")
            frame_counts = self._scene_frame_counts(seconds_per_scene, scene_count, fps, target_duration)
            if max(frame_counts) > 257:
                raise MediaGenerationError("MEDIA_PARAMETER_INVALID", "单个短剧片段超过 257 帧，请降低时长或帧率", "drama_parameters")
            language = target_language(prompt)
            if progress:
                progress("建立短剧世界与角色设定")
            visual_bible = self._visual_bible(prompt, language)
            narration_enabled = self._narration_requested(prompt, narration, narration_requested)
            storyboard = self._storyboard_batches(
                prompt, scene_count, visual_bible, language, progress, native_motion=True,
                narration_requested=narration_enabled,
            )
            specifications = []
            for index, scene in enumerate(storyboard, 1):
                reference = None
                if index == 1:
                    if progress:
                        progress("生成短剧首帧参考图")
                    reference = destination.parent / destination.stem / "scene_1.png"
                    reference.parent.mkdir(parents=True, exist_ok=True)
                    self.hub.run(
                        "image_generation", lambda: StableDiffusionImageGenerator(self.image_model_path, pixel_art=self.pixel_art).load(),
                        lambda model: model.generate(
                            self._scene_prompt(scene, visual_bible), reference,
                            width=width, height=height, steps=image_steps, seed=43,
                            negative_prompt=self._negative_prompt(f"{scene['image_prompt']} {scene.get('motion_prompt', '')}"),
                        ),
                    )
                    validation = self._check_subject(reference, f"{scene['image_prompt']} {scene.get('motion_prompt', '')}")
                    if validation["status"] == "failed":
                        if progress:
                            progress("首帧主体检查未通过，更换随机种子重试一次")
                        self.hub.run(
                            "image_generation", lambda: StableDiffusionImageGenerator(self.image_model_path, pixel_art=self.pixel_art).load(),
                            lambda model: model.generate(
                                self._scene_prompt(scene, visual_bible), reference,
                                width=width, height=height, steps=image_steps, guidance=7.5, seed=143,
                                negative_prompt=self._negative_prompt(f"{scene['image_prompt']} {scene.get('motion_prompt', '')}"),
                            ),
                        )
                        validation = self._check_subject(reference, f"{scene['image_prompt']} {scene.get('motion_prompt', '')}", attempt=2)
                    if validation["status"] == "failed":
                        raise MediaGenerationError("MEDIA_SUBJECT_MISMATCH", "两次首帧生成均未确认目标主体", "drama_reference_validation")
                if progress:
                    progress(f"规划分场运动与镜头 {index}/{scene_count}")
                motion_prompt = self._native_motion_prompt(scene, visual_bible, index, progress)
                specifications.append((scene, motion_prompt, reference))
            output_directory = destination.parent / destination.stem
            audio_records = self._drama_audio(
                storyboard, language, narration, output_directory, progress,
                include_generated=narration_enabled,
            )
            scenes = []
            timeline = []
            cursor = 0.0
            for index, ((scene, motion_prompt, reference), audio) in enumerate(zip(specifications, audio_records), 1):
                frame_count = frame_counts[index - 1]
                if audio["duration_seconds"] > 0:
                    frame_count = max(frame_count, ((math.ceil(audio["duration_seconds"] * fps) - 1) // 8) * 8 + 1)
                if frame_count > 257:
                    raise MediaGenerationError(
                        "MEDIA_PARAMETER_INVALID", f"分场 {index} 的完整旁白需要超过 257 帧；请缩短旁白或调整分场",
                        "audio_timeline",
                    )
                scene_id = f"scene_{index}"
                scenes.append(DramaScene(
                    scene_id=scene_id, visual_prompt=scene["image_prompt"],
                    motion_prompt=motion_prompt, narration=audio["text"],
                    reference_path=str(reference) if reference else None,
                    width=width, height=height, frames=frame_count, fps=fps, steps=self.native_steps,
                    audio_path=audio["audio_path"], audio_start=cursor,
                    audio_duration=audio["duration_seconds"], audio_speed=audio["speed"],
                ))
                timeline.append({
                    "scene_id": scene_id, "start_seconds": cursor,
                    "video_duration_seconds": frame_count / fps,
                    "audio_duration_seconds": audio["duration_seconds"],
                    "audio_path": audio["audio_path"], "speed": audio["speed"],
                })
                cursor += frame_count / fps
            soundtrack = SoundtrackComposer.compose(prompt, cursor)
            plan = DramaPlan(
                title=destination.stem, source_prompt=prompt,
                world_bible=visual_bible, scenes=scenes,
                metadata={
                    "offload_mode": self.native_backend.offload_mode, "native_steps": self.native_steps,
                    "requested_scene_seconds": seconds_per_scene,
                    "native_scene_seconds": sum(frame_counts) / len(frame_counts) / fps,
                    "scene_frame_counts": frame_counts, "requested_total_seconds": target_duration,
                    "sync_mode": sync_mode, "audio_timeline": timeline,
                    "narration_language": language,
                },
            )
            if progress:
                progress("按短剧剧本和分场时间轴生成原生视频片段")
            result = self.hub.run(
                "native_video", lambda: self.native_backend,
                lambda backend: DramaProducer(backend, progress, scene_validator=self._check_subject).produce(
                    plan, destination, background_audio=soundtrack,
                ),
            )
            self._validate_drama_subjects(destination, storyboard)
            result.update({
                "source_prompt": prompt, "style_name": self._requested_style,
                "soundtrack": self._soundtrack_metadata(soundtrack),
                "narration": [audio["text"] for audio in audio_records if audio["text"]],
                "narration_language": language,
                "prosody_plan": [audio["prosody_plan"] for audio in audio_records],
                "sync_mode": sync_mode, "audio_timeline": timeline,
                "planning_warnings": self._planning_warnings,
                "subject_validation": self._subject_validation,
                "raw_data_directory": str(self.data_directory / self._current_task_id),
                "self_models": self.coordinator.status() if self.coordinator else {"enabled": False},
                "native_backend_status": self.native_backend.status(),
                "vision_resources": self.hub.status(),
            })
            if any(item.get("status") == "review" for item in self._subject_validation):
                result["notice"] += " 部分末帧视觉判断不确定，需人工复核，不作为人物一致性或审美质量认证。"
            return result

    def _validate_drama_subjects(self, destination: Path, storyboard: list[dict[str, str]]) -> None:
        self._subject_validation = [
            item for item in self._subject_validation
            if item.get("status") != "deferred" and "正在运行" not in item.get("error", "")
        ]
        pending = []
        for record, scene in zip(self._result_scenes(destination), storyboard):
            clip = Path(record.get("clip_path") or "")
            last_frame = destination.parent / destination.stem / f"{record['scene_id']}_last.png"
            evidence_path = clip if clip.is_file() else last_frame
            if not evidence_path.is_file():
                record["subject_validation"] = {"status": "not_evaluated", "reason": "没有可复核的视频或末帧"}
                continue
            pending.append((record, evidence_path, f"{scene['image_prompt']} {scene.get('motion_prompt', '')}"))

        def validate(_model) -> None:
            for record, evidence_path, context in pending:
                validation = self._check_subject(evidence_path, context, attempt=2)
                record["subject_validation"] = validation
                self._record_raw("subject_validation", json.dumps(self._subject_validation, ensure_ascii=False))
                if validation["status"] == "failed":
                    raise MediaGenerationError(
                        "MEDIA_SUBJECT_MISMATCH", f"分场 {record['scene_id']} 的多帧主体复核未通过",
                        "video_frame_subject_validation",
                    )

        requires_vision = any(is_chicken_prompt(context) or self.is_human_prompt(context) for _, _, context in pending)
        if requires_vision and self.vision_model_path is not None:
            from multimodal.vision import QwenVisionAnalyzer
            self.hub.run(
                "vision", lambda: QwenVisionAnalyzer(self.vision_model_path, max_tokens=192).load(), validate,
            )
        else:
            validate(None)

    def _result_scenes(self, destination: Path) -> list[dict[str, Any]]:
        metadata = destination.with_suffix(".drama.json")
        if not metadata.is_file():
            return []
        return json.loads(metadata.read_text(encoding="utf-8")).get("scenes", [])

    def _drama_audio(
        self, storyboard: list[dict[str, str]], language: str, override: str | None,
        output_directory: Path, progress: Callable[[str], None] | None,
        include_generated: bool = True,
    ) -> list[dict[str, Any]]:
        texts = self._scene_narrations(storyboard, language, override, include_generated)
        output_directory.mkdir(parents=True, exist_ok=True)
        if not any(texts):
            return [
                {"audio_path": None, "duration_seconds": 0.0, "text": "", "speed": 1.0, "prosody_plan": {}}
                for _ in texts
            ]

        def produce(model):
            records = []
            for index, text in enumerate(texts, 1):
                if not text:
                    records.append({"audio_path": None, "duration_seconds": 0.0, "text": "", "speed": 1.0, "prosody_plan": {}})
                    continue
                if progress:
                    progress(f"合成分场语音 {index}/{len(texts)}")
                prosody = self.prosody_plan(text)
                speed = float(prosody.get("speed", 1.0))
                samples, rate = model.synthesize(
                    text, speed, pause_seconds=float(prosody.get("pause_seconds", 0.18)),
                )
                path = output_directory / f"scene_{index}_narration.mp3"
                media = MediaEncoder.write_mp3(samples, rate, path)
                records.append({
                    "audio_path": str(path), "duration_seconds": float(media["duration_seconds"]),
                    "text": text, "speed": speed, "prosody_plan": prosody,
                })
            return records

        return self.hub.run("speech_synthesis", self.tts_loader, produce)

    def _scene_narrations(
        self, scenes: list[dict[str, str]], language: str, override: str | None,
        include_generated: bool = True,
    ) -> list[str]:
        if not include_generated and override is None:
            return [""] * len(scenes)
        if override is not None:
            text = self._resolve_narration([], language, override)
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if len(lines) == len(scenes):
                return lines
            return [text, *([""] * (len(scenes) - 1))]
        return [self._localize_narration(scene["narration"], language) for scene in scenes]

    def _generate_scene_images(
        self, scenes: list[dict[str, str]], visual_bible: str, directory: Path, steps: int,
        progress: Callable[[str], None] | None = None,
        width: int = 768, height: int = 448,
    ) -> tuple[list[Path], list[dict[str, Any]]]:
        if not scenes:
            raise MediaGenerationError("MEDIA_PLAN_INVALID", "没有可生成的分镜", "storyboard_images")
        first_path = directory / "scene_1.png"
        if progress:
            progress(f"生成视觉分镜 1/{len(scenes)}")
        self.hub.run(
            "image_generation", lambda: StableDiffusionImageGenerator(self.image_model_path, pixel_art=self.pixel_art).load(),
            lambda model: model.generate(
                self._scene_prompt(scenes[0], visual_bible), first_path, steps=steps, seed=43,
                width=width, height=height, guidance=7.5,
                negative_prompt=self._negative_prompt(scenes[0]["image_prompt"]),
            ),
        )
        validation = self._check_subject(first_path, scenes[0]["image_prompt"])
        if validation["status"] == "failed":
            if progress:
                progress("主体检查未通过，增强目标主体与构图并重试")
            self.hub.run(
                "image_generation", lambda: StableDiffusionImageGenerator(self.image_model_path, pixel_art=self.pixel_art).load(),
                lambda model: model.generate(
                    self._scene_prompt(scenes[0], visual_bible), first_path,
                    steps=steps, guidance=7.5, seed=143, width=width, height=height,
                    negative_prompt=self._negative_prompt(scenes[0]["image_prompt"]),
                ),
            )
            validation = self._check_subject(first_path, scenes[0]["image_prompt"], attempt=2)
            if validation["status"] == "failed":
                raise MediaGenerationError(
                    "MEDIA_SUBJECT_MISMATCH",
                    f"两次生成均未确认目标主体：{validation.get('analysis', '')[:180]}",
                    "visual_subject_validation",
                )
        if validation["status"] == "review":
            self._planning_warnings.append("视觉模型无法完全确认主体，请人工复核")
        paths = [first_path]
        scores: list[dict[str, Any]] = []
        history = [self._read_image(first_path)]
        for index, scene in enumerate(scenes[1:], 2):
            if progress:
                progress(f"以上一段末帧延续视觉分镜 {index}/{len(scenes)}")
            reference = self.continuity.reference_frame(history)
            destination = directory / f"scene_{index}.png"
            self.hub.run(
                "image_continuation", lambda: StableDiffusionImg2ImgGenerator(self.image_model_path, pixel_art=self.pixel_art).load(),
                lambda model: model.generate_continuation(
                    self._scene_prompt(scene, visual_bible), reference, destination,
                    strength=self.continuity_strength, steps=steps, seed=42 + index,
                    negative_prompt=self._negative_prompt(f"{scene['image_prompt']} {scene.get('motion_prompt', '')}"),
                ),
            )
            candidate = self._read_image(destination)
            score = self.continuity.compare(reference, candidate)
            validation = self._check_subject(destination, scene["image_prompt"])
            if validation["status"] == "failed":
                self.hub.run(
                    "image_continuation", lambda: StableDiffusionImg2ImgGenerator(self.image_model_path, pixel_art=self.pixel_art).load(),
                    lambda model: model.generate_continuation(
                        self._scene_prompt(scene, visual_bible), reference, destination,
                        strength=0.65, steps=steps, guidance=7.5, seed=202 + index,
                        negative_prompt=self._negative_prompt(f"{scene['image_prompt']} {scene.get('motion_prompt', '')}"),
                    ),
                )
                candidate = self._read_image(destination)
                score = self.continuity.compare(reference, candidate)
                validation = self._check_subject(destination, scene["image_prompt"], attempt=2)
                if validation["status"] == "failed":
                    raise MediaGenerationError(
                        "MEDIA_SUBJECT_MISMATCH", f"分镜 {index} 未确认目标主体", "visual_subject_validation",
                    )
            plan = self.coordinator.transition_plan(score) if self.coordinator else {
                "label": "transition_blend", "strength": 0.35, "frames": 6, "use_previous": True, "backend": "deterministic",
            }
            if plan["label"] == "transition_regenerate":
                regenerated = directory / f"scene_{index}_regenerated.png"
                self.hub.run(
                    "image_continuation", lambda: StableDiffusionImg2ImgGenerator(self.image_model_path, pixel_art=self.pixel_art).load(),
                    lambda model: model.generate_continuation(
                        self._scene_prompt(scene, visual_bible), reference, regenerated,
                        strength=plan["strength"], steps=steps, seed=142 + index,
                        negative_prompt=self._negative_prompt(f"{scene['image_prompt']} {scene.get('motion_prompt', '')}"),
                    ),
                )
                alternative = self._read_image(regenerated)
                alternative_score = self.continuity.compare(reference, alternative)
                if alternative_score.luminance_ssim >= score.luminance_ssim:
                    candidate = alternative
                    destination = regenerated
                    score = alternative_score
                    plan["accepted"] = True
                else:
                    plan["accepted"] = False
                    self._planning_warnings.append(f"分镜 {index} 连续性未提升，保留原候选")
            elif not plan.get("use_previous", True):
                self.hub.run(
                    "image_generation", lambda: StableDiffusionImageGenerator(self.image_model_path, pixel_art=self.pixel_art).load(),
                    lambda model: model.generate(
                        self._scene_prompt(scene, visual_bible), destination, steps=steps, seed=82 + index,
                        width=width, height=height, guidance=7.5,
                        negative_prompt=self._negative_prompt(f"{scene['image_prompt']} {scene.get('motion_prompt', '')}"),
                    ),
                )
                candidate = self._read_image(destination)
                score = self.continuity.compare(reference, candidate)
            scores.append({
                "from_scene": index - 1, "to_scene": index,
                "path": str(destination), **score.to_dict(), "plan": plan,
            })
            paths.append(destination)
            history = [*history[-2:], candidate]
        return paths, scores

    def _visual_bible(self, prompt: str, language: str) -> str:
        response = self.model_provider().generate(GenerationRequest(
            prompt=(
                f"为以下视频建立简洁视觉设定表，固定主体外观、场景、时间、色调、镜头风格和必须保持的元素：{prompt}\n"
                "输出英文短句，禁止添加与创意冲突的新角色。"
            ),
            system_prompt=self._style_prompt("You are EvoMind's visual continuity director. Output only an English visual bible."),
            max_tokens=220, temperature=0.2, seed=42,
            metadata={"purpose": "video_visual_bible", "language": language},
        ))
        self._record_raw("visual_bible", response.text)
        bible = StructuredMediaParser.prompt_text(response.text.strip())
        if not bible:
            raise MediaGenerationError("MEDIA_PLAN_INVALID", "视觉设定表为空", "visual_bible")
        return self._english_prompt(bible[:1000], "visual_bible")

    def _compact_motion_prompt(self, prompt: str) -> str:
        response = self.model_provider().generate(GenerationRequest(
            prompt=(
                "Compress this image-to-video prompt to at most 50 English words. Preserve the exact subject count, "
                "appearance, clothing, full-body action, camera, stage and ending pose. Do not add new characters or explanations.\n"
                f"{prompt}"
            ),
            system_prompt="You are a precise video prompt editor. Output only a compact natural English prompt.",
            max_tokens=110, temperature=0.0, seed=96,
            metadata={"purpose": "native_motion_compaction"},
        ))
        self._record_raw("native_motion_compaction", response.text)
        compact = self._english_prompt(response.text, "native_motion_compaction")
        if not compact:
            raise MediaGenerationError("MEDIA_PLAN_INVALID", "运动提示压缩结果为空", "native_motion_compaction")
        return compact

    def _native_motion_prompt(
        self, scene: dict[str, str], visual_bible: str, index: int,
        progress: Callable[[str], None] | None = None,
    ) -> str:
        context = f"{scene['image_prompt']} {scene.get('motion_prompt', scene['image_prompt'])}"
        constraints = self._style_prompt(self._subject_constraints(context))
        if self.is_dance_prompt(context):
            constraints += ", continuous full-body dance, weight shifts, coordinated arm gestures, stable stage, no sliding, no body morphing"
        response = self.model_provider().generate(GenerationRequest(
            prompt=(
                f"Visual bible: {visual_bible}\nScene image: {scene['image_prompt']}\n"
                f"Scene motion: {scene.get('motion_prompt', scene['image_prompt'])}\n"
                f"Mandatory constraints: {constraints}\n"
                "Write one LTX image-to-video prompt of at most 60 English words. Preserve subject identity, number, "
                "clothing, location, action, camera movement and the ending state. Do not invent new characters."
            ),
            system_prompt="You are EvoMind's motion director. Output only a precise natural English video prompt, never JSON or commentary.",
            max_tokens=160, temperature=0.1, seed=52 + index,
            metadata={"purpose": "native_motion_prompt", "scene": index},
        ))
        self._record_raw(f"native_motion_prompt_scene_{index}", response.text)
        prompt = self._english_prompt(response.text, f"native_motion_prompt_scene_{index}")
        if not prompt:
            raise MediaGenerationError("MEDIA_PLAN_INVALID", "原生视频运动提示为空", "native_motion_prompt")
        if index > 1:
            prompt = (
                "Preserve the same subject identity, appearance, clothing, colors and setting as the previous-frame reference. "
                "Do not change subject count, clothing or identity. " + prompt
            )
        prepared = self.native_backend.prepare_prompt(prompt)
        compaction = self.native_backend.last_prompt_compaction
        self._record_raw(f"native_prompt_preparation_scene_{index}", json.dumps({
            "source": prompt, "prepared": prepared, "compaction": compaction,
        }, ensure_ascii=False))
        if compaction and progress is not None:
            progress(f"分场 {index} 的运动提示已在模型卸载前完成压缩")
        return prepared

    @staticmethod
    def _narration_requested(prompt: str, override: str | None, requested: bool | None) -> bool:
        if override is not None:
            return True
        if requested is not None:
            return requested
        if re.search(r"无旁白|不要旁白|无需旁白|silent|no narration|without narration", prompt, re.IGNORECASE):
            return False
        return bool(re.search(r"旁白|配音|解说|朗读|narration|voiceover|voice[- ]over|spoken", prompt, re.IGNORECASE))

    def _storyboard_batches(
        self, prompt: str, count: int, visual_bible: str, language: str,
        progress: Callable[[str], None] | None = None, native_motion: bool = False,
        narration_requested: bool = True,
    ) -> list[dict[str, str]]:
        scenes = []
        for start in range(0, count, 4):
            batch_count = min(4, count - start)
            if progress:
                progress(f"规划分镜 {start + 1}-{start + batch_count}/{count}")
            scenes.extend(self._storyboard(
                prompt, batch_count, start + 1, count, visual_bible, language, progress, native_motion,
                narration_requested,
            ))
        if len(scenes) != count:
            raise MediaGenerationError("MEDIA_PLAN_INVALID", "分批分镜数量不一致", "storyboard_batches")
        return scenes

    def _storyboard(
        self, prompt: str, count: int, start: int, total: int, visual_bible: str, language: str,
        progress: Callable[[str], None] | None = None, native_motion: bool = False,
        narration_requested: bool = True,
    ) -> list[dict[str, str]]:
        narration_rule = (
            ("narration 必须是自然中文" if language == "zh" else "narration must be natural English")
            if narration_requested else
            ("narration 必须为空字符串，不要编写或朗读额外解说" if language == "zh" else "narration must be an empty string; do not add spoken narration")
        )
        motion_rule = (
            "每个分镜额外包含英文 motion_prompt，描述具体主体动作、镜头运动和结束状态，不超过80词；"
            "人物场景必须重复人物数量、服装和外观，舞蹈使用全身固定舞台视角，明确重心转移、手脚协调及结束姿势；"
            'JSON 结构为 {"scenes":[{"image_prompt":"...","motion_prompt":"...","narration":"..."}]}。'
            if native_motion else ""
        )
        shot = self.coordinator.shot_plan(prompt) if self.coordinator else {"label": "unknown", "guide": ""}
        style_rule = self._style_prompt("Keep every frame in this exact rendering style and palette.")
        response = self.model_provider().generate(GenerationRequest(
            prompt=(
                f"把以下创意拆成第 {start} 到第 {start + count - 1} 个分镜（全片共 {total} 个）：{prompt}\n"
                f"本批必须有 {count} 个连续分镜，并保持视觉设定不变：{visual_bible}\n"
                f"镜头规划参考：{shot.get('guide', '')}\n{style_rule}\n"
                f"每个分镜包含英文 image_prompt 和 narration；{narration_rule}。{motion_rule}"
                "只输出合法 JSON 对象，不要 Markdown、注释或额外说明；image_prompt 不超过45词。"
            ),
            system_prompt="你是EvoMind 的视听分镜导演。场景、主体和镜头风格必须连续，剧情可以推进。输出必须是完整合法 JSON。",
            max_tokens=1400, temperature=0.2, seed=42 + start,
            metadata={"purpose": "video_storyboard", "language": language, "response_format": {"type": "json_object"}},
        ))
        self._record_raw("storyboard", response.text)
        try:
            scenes, warnings = StructuredMediaParser.parse_scenes(response.text, count, prompt, visual_bible)
        except MediaGenerationError as exc:
            if exc.code != "MEDIA_JSON_INVALID":
                raise
            if progress:
                progress("分镜 JSON 校验失败，执行一次有界修复")
            repaired = self.model_provider().generate(GenerationRequest(
                prompt=(
                    f"将以下分镜修复为严格合法的 JSON，保持原有主体、动作、语言和分场数量 {count}，"
                    "不得新增人物或改变剧情。只输出 {\"scenes\":[...]}，每项包含 image_prompt、motion_prompt、narration。"
                    f"{narration_rule}\n原始输出：\n{response.text}"
                ),
                system_prompt="你是严格的 JSON 修复器。只输出合法 JSON 对象，禁止 Markdown 或解释。",
                max_tokens=1400, temperature=0.0, seed=142 + start,
                metadata={"purpose": "storyboard_json_repair", "response_format": {"type": "json_object"}},
            ))
            self._record_raw("storyboard_repair", repaired.text)
            try:
                scenes, warnings = StructuredMediaParser.parse_scenes(repaired.text, count, prompt, visual_bible)
            except MediaGenerationError as repair_error:
                raise MediaGenerationError(
                    "MEDIA_JSON_INVALID", f"原始分镜无效：{exc}；一次修复后仍无效：{repair_error}", "storyboard_repair",
                ) from repair_error
        self._planning_warnings.extend(warnings)
        if warnings and progress:
            progress(f"分镜结构修正：{warnings[0]}")
        if shot.get("label") != "unknown":
            for scene in scenes:
                scene["shot_plan"] = shot["label"]
        return scenes

    def _scene_prompt(self, scene: dict[str, str], visual_bible: str) -> str:
        guide = " ".join(visual_bible.split()[:28])
        scene_prompt = " ".join(scene["image_prompt"].split()[:40])
        constraints = self._subject_constraints(f"{scene['image_prompt']} {scene.get('motion_prompt', '')}")
        return clip_prompt(self._style_prompt(self._english_prompt(f"{constraints}. {scene_prompt}. {guide}", "storyboard_image_prompt")), max_words=60)

    def _resolve_narration(
        self, scenes: list[dict[str, str]], language: str, override: str | None,
    ) -> str:
        if override is not None:
            if not isinstance(override, str) or not override.strip():
                raise MediaGenerationError("MEDIA_PARAMETER_INVALID", "明确指定的旁白必须是非空文本", "narration")
            return self._localize_narration(override.strip(), language)
        return self._localize_narration("\n".join(scene["narration"] for scene in scenes), language)

    def _localize_narration(self, narration: str, language: str) -> str:
        if not narration.strip():
            return ""
        if matches_language(narration, language):
            return narration
        if language == "zh":
            instruction, system = f"将以下视频旁白翻译为自然、简洁的中文，只输出中文旁白：{narration}", "你是EvoMind 的中文旁白编辑，必须输出自然中文，不解释。"
        else:
            instruction, system = f"Translate this narration into natural concise English only: {narration}", "You are EvoMind's English narration editor. Output natural English only."
        response = self.model_provider().generate(GenerationRequest(
            prompt=instruction, system_prompt=system,
            max_tokens=700, temperature=0.1, seed=42,
            metadata={"purpose": "narration_language_localization", "language": language},
        ))
        return StructuredMediaParser.narration_text(response.text.strip())

    @staticmethod
    def _read_image(path: Path):
        from PIL import Image
        with Image.open(path) as image:
            return image.convert("RGB")
