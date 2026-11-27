from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np
import soundfile as sf
from PIL import Image

from multimodal.continuity import TemporalContinuityController


class MediaEncoder:
    @staticmethod
    def _ffmpeg(arguments: list[str], timeout: int = 3600) -> None:
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *arguments]
        completed = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"本地媒体编码失败：{completed.stderr[-2000:]}")

    @staticmethod
    def write_mp3(samples: np.ndarray, sample_rate: int, destination: str | Path) -> dict:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        if samples.size == 0:
            raise ValueError("没有可编码的音频采样")
        with tempfile.TemporaryDirectory() as temporary:
            wav = Path(temporary) / "audio.wav"
            sf.write(wav, samples, sample_rate, subtype="PCM_16")
            MediaEncoder._ffmpeg([
                "-i", str(wav), "-vn", "-codec:a", "libmp3lame", "-q:a", "3", str(path),
            ], timeout=300)
        return MediaEncoder.probe(path)

    @staticmethod
    def write_mp4(
        images: list[Image.Image],
        destination: str | Path,
        audio_path: str | Path | None = None,
        seconds_per_image: float = 4.0,
        fps: int = 24,
        transition_frames: int = 0,
    ) -> dict:
        if not images:
            raise ValueError("视频至少需要一个图像分镜")
        if not 0.2 <= seconds_per_image <= 60:
            raise ValueError("单个分镜时长必须位于 0.2 到 60 秒")
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        scene_count = len(images)
        if transition_frames > 0:
            expanded = []
            for index, image in enumerate(images):
                expanded.append(image)
                if index < len(images) - 1:
                    expanded.extend(TemporalContinuityController.transition_frames(
                        image, images[index + 1], transition_frames
                    ))
            images = expanded
        duration = scene_count * seconds_per_image
        if audio_path:
            audio_duration = MediaEncoder.probe(audio_path)["duration_seconds"]
            duration = max(duration, audio_duration)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            concat = directory / "slides.ffconcat"
            lines = ["ffconcat version 1.0"]
            for index, source in enumerate(images):
                image_path = directory / f"scene_{index}.png"
                source.convert("RGB").save(image_path, format="PNG")
                lines.extend([f"file '{image_path.as_posix()}'", f"duration {seconds_per_image}"])
            lines.append(f"file '{(directory / f'scene_{len(images) - 1}.png').as_posix()}'")
            concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
            arguments = [
                "-f", "concat", "-safe", "0", "-i", str(concat),
            ]
            if audio_path:
                arguments.extend(["-i", str(audio_path)])
            arguments.extend([
                "-vf", f"fps={fps},scale=640:480:force_original_aspect_ratio_decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
                "-t", f"{duration:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            ])
            if audio_path:
                arguments.extend(["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-af", "apad"])
            arguments.extend(["-movflags", "+faststart", str(path)])
            MediaEncoder._ffmpeg(arguments)
        result = MediaEncoder.probe(path)
        result["transition_frames"] = transition_frames
        return result

    @staticmethod
    def probe(path: str | Path) -> dict:
        with av.open(str(path)) as container:
            return {
                "path": str(path), "format": container.format.name,
                "duration_seconds": float(container.duration / av.time_base) if container.duration else 0.0,
                "size_bytes": Path(path).stat().st_size,
                "streams": [{"type": stream.type, "codec": stream.codec_context.name} for stream in container.streams],
            }
