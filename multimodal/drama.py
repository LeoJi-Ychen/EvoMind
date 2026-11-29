from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from multimodal.continuity import TemporalContinuityController
from multimodal.encoder import MediaEncoder
from multimodal.errors import MediaGenerationError
from multimodal.native_video import NativeVideoBackend
from multimodal.timeline import TimelineMixer


@dataclass(slots=True)
class DramaScene:
    scene_id: str
    visual_prompt: str
    motion_prompt: str
    narration: str = ""
    reference_path: str | None = None
    width: int = 512
    height: int = 320
    frames: int = 9
    fps: int = 8
    steps: int = 8
    audio_path: str | None = None
    audio_start: float = 0.0
    audio_duration: float = 0.0
    audio_speed: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id, "visual_prompt": self.visual_prompt,
            "motion_prompt": self.motion_prompt, "narration": self.narration,
            "reference_path": self.reference_path, "width": self.width,
            "height": self.height, "frames": self.frames, "fps": self.fps, "steps": self.steps,
            "audio_path": self.audio_path, "audio_start": self.audio_start,
            "audio_duration": self.audio_duration, "audio_speed": self.audio_speed,
        }


@dataclass(slots=True)
class DramaPlan:
    title: str
    source_prompt: str
    world_bible: str
    scenes: list[DramaScene]
    seed: int = 42
    backend: str = "ltx_image_to_video"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title, "source_prompt": self.source_prompt,
            "world_bible": self.world_bible, "seed": self.seed,
            "backend": self.backend, "scenes": [scene.to_dict() for scene in self.scenes],
            "metadata": self.metadata,
        }


class DramaProducer:
    def __init__(
        self, backend: NativeVideoBackend, progress: Callable[[str], None] | None = None,
        scene_validator: Callable[[Path, str, int], dict[str, Any]] | None = None,
    ) -> None:
        self.backend = backend
        self.progress = progress
        self.scene_validator = scene_validator

    def _generate_validated_clip(
        self, scene: DramaScene, reference: Image.Image | None, seed: int, index: int, destination: Path,
    ) -> tuple[dict[str, Any], np.ndarray, dict[str, Any] | None, int]:
        for attempt in (1, 2):
            clip = self.backend.generate(
                scene.motion_prompt, reference_image=reference,
                width=scene.width, height=scene.height, num_frames=scene.frames,
                frame_rate=scene.fps, seed=seed + (attempt - 1) * 101,
                num_inference_steps=scene.steps,
                progress=lambda current, total: self.progress(
                    f"分场 {scene.scene_id} 去噪 {current}/{total}（第 {attempt} 次）"
                ) if self.progress else None,
                stage_progress=lambda message: self.progress(
                    f"分场 {scene.scene_id}：{message}"
                ) if self.progress else None,
            )
            frames = np.asarray(clip["frames"])
            expected_shape = (scene.frames, scene.height, scene.width, 3)
            if frames.shape != expected_shape or frames.dtype != np.uint8:
                raise ValueError(f"视频后端返回的帧格式不正确：{frames.shape}/{frames.dtype}")
            validation = None
            if self.scene_validator is not None:
                last_frame = destination.parent / destination.stem / f"{scene.scene_id}_last.png"
                last_frame.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(frames[-1]).save(last_frame)
                if self.progress:
                    self.progress(f"分场 {scene.scene_id}：视觉主体复核")
                validation = self.scene_validator(
                    last_frame, f"{scene.visual_prompt} {scene.motion_prompt}", attempt,
                )
            if validation is None or validation.get("status") != "failed":
                return clip, frames, validation, attempt
            if attempt == 2:
                raise MediaGenerationError(
                    "MEDIA_SUBJECT_MISMATCH", f"分场 {scene.scene_id} 两次生成均未确认目标主体",
                    "video_frame_subject_validation",
                )
            if self.progress:
                self.progress(f"分场 {scene.scene_id} 主体检查未通过，更换种子重试一次")
        raise AssertionError("不可达的视频重试状态")

    def _resume_records(self, plan: DramaPlan, destination: Path) -> tuple[list[dict[str, Any]], Image.Image | None]:
        metadata_path = destination.with_suffix(".drama.json")
        if not metadata_path.is_file():
            return [], None
        try:
            previous = json.loads(metadata_path.read_text(encoding="utf-8"))
            if previous.get("plan") != plan.to_dict():
                return [], None
            records = []
            previous_frame = None
            for scene, record in zip(plan.scenes, previous.get("scenes", [])):
                if record.get("scene_id") != scene.scene_id or record.get("frame_count") != scene.frames:
                    break
                clip_path = destination.parent / destination.stem / f"{scene.scene_id}.mp4"
                info = MediaEncoder.probe(clip_path)
                stream = next(item for item in info["streams"] if item["type"] == "video")
                if (
                    stream["frames"] != scene.frames or (stream["width"], stream["height"]) != (scene.width, scene.height)
                    or abs(float(stream["fps"]) - scene.fps) > 0.001 or stream["codec"] != "h264"
                ):
                    break
                last_frame = None
                for frame in MediaEncoder.read_mp4_frames([clip_path]):
                    last_frame = frame
                if last_frame is None:
                    break
                last_frame_path = destination.parent / destination.stem / f"{scene.scene_id}_last.png"
                if not last_frame_path.exists():
                    Image.fromarray(last_frame).save(last_frame_path)
                records.append(record)
                previous_frame = Image.fromarray(last_frame)
            return records, previous_frame
        except MemoryError:
            raise
        except Exception:
            return [], None

    def produce(
        self, plan: DramaPlan, destination: str | Path, audio_path: str | Path | None = None,
        background_audio: dict[str, Any] | None = None, resume: bool = True,
    ) -> dict[str, Any]:
        if not plan.scenes:
            raise ValueError("短剧至少需要一个分场")
        destination = Path(destination)
        if len({scene.fps for scene in plan.scenes}) != 1:
            raise ValueError("当前合成器要求所有分场使用相同帧率")
        destination.parent.mkdir(parents=True, exist_ok=True)
        metadata_path = destination.with_suffix(".drama.json")
        started = time.monotonic()
        records, previous_frame = self._resume_records(plan, destination) if resume else ([], None)
        resumed_count = len(records)
        clip_paths = [
            destination.parent / destination.stem / f"{record['scene_id']}.mp4" for record in records
        ]
        generated_frames = sum(record["frame_count"] for record in records)
        if not records:
            metadata_path.write_text(json.dumps({
                "state": "running", "plan": plan.to_dict(), "scenes": [],
            }, ensure_ascii=False, indent=2), encoding="utf-8")
        elif self.progress:
            self.progress(f"通过帧数、尺寸和编码检查，复用 {resumed_count} 个已生成分场")
        for scene in plan.scenes:
            if self.progress:
                self.progress(f"分场 {scene.scene_id}：加载视频权重前预编码文本")
            self.backend.prepare_conditioning(
                scene.motion_prompt,
                stage_progress=lambda message: self.progress(
                    f"分场 {scene.scene_id}：{message}"
                ) if self.progress else None,
            )
        for index, scene in enumerate(plan.scenes, 1):
            if index <= resumed_count:
                if self.progress:
                    self.progress(f"复用已验证分场 {index}/{len(plan.scenes)}：{scene.scene_id}")
                continue
            reference = previous_frame
            if scene.reference_path:
                with Image.open(scene.reference_path) as image:
                    reference = image.convert("RGB")
            if self.progress:
                self.progress(f"原生视频分场 {index}/{len(plan.scenes)}：{scene.scene_id}")
            clip, frames, subject_validation, attempts = self._generate_validated_clip(
                scene, reference, plan.seed + index - 1, index, destination,
            )
            clip_path = destination.parent / destination.stem / f"{scene.scene_id}.mp4"
            MediaEncoder.write_mp4_frames(
                frames, clip_path, scene.fps, scene.frames,
                progress=lambda message: self.progress(f"分场 {scene.scene_id}：{message}") if self.progress else None,
            )
            clip_paths.append(clip_path)
            generated_frames += len(frames)
            boundary = TemporalContinuityController.compare(
                previous_frame, Image.fromarray(frames[0])
            ).to_dict() if previous_frame is not None else None
            records.append({
                "scene_id": scene.scene_id, "clip_path": str(clip_path),
                "frame_count": len(frames), "backend": clip["backend"],
                "native_motion": bool(clip.get("native_motion", False)),
                "elapsed_seconds": clip["elapsed_seconds"], "seed": clip["seed"], "steps": clip["steps"],
                "encoder": clip["encoder"], "offload_mode": clip["offload_mode"],
                "reference_path": scene.reference_path,
                "generation_attempts": attempts, "subject_validation": subject_validation,
                "previous_frame_conditioning": previous_frame is not None or bool(scene.reference_path),
                "temporal_metrics": TemporalContinuityController.measure_motion(frames),
                "boundary_continuity": boundary,
            })
            metadata_path.write_text(json.dumps({
                "state": "running", "plan": plan.to_dict(), "scenes": records,
                "elapsed_seconds": time.monotonic() - started,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            previous_frame = Image.fromarray(frames[-1])
        timeline = None
        if any(scene.audio_path for scene in plan.scenes):
            timeline = TimelineMixer.mix(
                [
                    {
                        "scene_id": scene.scene_id, "audio_path": scene.audio_path,
                        "start_seconds": scene.audio_start,
                    }
                    for scene in plan.scenes if scene.audio_path
                ],
                destination.parent / destination.stem / "narration.mp3",
                generated_frames / plan.scenes[0].fps, background_audio,
            )
            audio_path = timeline["path"]
        if self.progress:
            self.progress("流式合并分场、音轨并验证 MP4")
        media = MediaEncoder.write_mp4_frames(
            MediaEncoder.read_mp4_frames(clip_paths), destination,
            plan.scenes[0].fps, generated_frames, audio_path,
            progress=self.progress,
        )
        native_motion = all(record["native_motion"] for record in records)
        metadata = {
            "state": "completed", "plan": plan.to_dict(), "scenes": records,
            "elapsed_seconds": time.monotonic() - started,
            "backend": plan.backend, "native_motion": native_motion,
            "generated_frame_count": generated_frames, "encoded_frame_count": media["frame_count"],
            "audio": {
                "path": str(audio_path) if audio_path else None,
                "generated_by": "local_scene_tts_and_procedural_audio" if audio_path else None,
                "timeline": timeline["tracks"] if timeline else [],
            },
            "validation_scope": "真实帧与编码验证，不承诺全片语义、主体、风格或动作质量",
        }
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            **media, "backend": plan.backend, "native_motion": native_motion,
            "metadata_path": str(metadata_path), "scenes": records,
            "scene_count": len(plan.scenes), "generated_frame_count": generated_frames,
            "audio_timeline": timeline["tracks"] if timeline else [],
            "plan": plan.to_dict(),
            "notice": "原生视频片段由 LTX 生成；旁白与音效由独立本地模块合成，不冒充原生音画一体模型。" + (
                " 本任务未请求音轨，输出为静音视频。" if not audio_path else ""
            ),
        }
