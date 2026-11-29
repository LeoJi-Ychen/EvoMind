from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable, Iterable
from itertools import chain
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np
import soundfile as sf
from PIL import Image

from multimodal.continuity import TemporalContinuityController


class MediaEncoder:
    _temp_root = Path("data/tmp")

    @classmethod
    def configure_temp_root(cls, path: str | Path) -> None:
        cls._temp_root = Path(path).resolve()
        cls._temp_root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def temporary_directory(cls) -> tempfile.TemporaryDirectory:
        cls._temp_root.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=cls._temp_root)

    @staticmethod
    def _ffmpeg(arguments: list[str], timeout: int | None = None) -> None:
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *arguments]
        completed = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"本地媒体编码失败：{completed.stderr[-2000:]}")

    @staticmethod
    def normalize_audio(samples: np.ndarray, target_rms: float = 0.08, peak_limit: float = 0.95) -> tuple[np.ndarray, dict[str, float]]:
        array = np.asarray(samples, dtype=np.float32)
        if not array.size or not np.isfinite(array).all():
            raise ValueError("音频为空或包含非有限采样")
        peak = float(np.max(np.abs(array)))
        if peak < 1e-8:
            raise ValueError("音频为静音，不能作为有效生成结果")
        rms = float(np.sqrt(np.mean(array**2)))
        if rms < 1e-8:
            raise ValueError("音频有效响度为零")
        gain = min(target_rms / rms, peak_limit / peak, 12.0)
        normalized = (array * gain).astype(np.float32)
        return normalized, {"gain": gain, "input_rms": rms, "output_rms": float(np.sqrt(np.mean(normalized**2))), "peak_limit": peak_limit}

    @staticmethod
    def write_mp3(samples: np.ndarray, sample_rate: int, destination: str | Path) -> dict:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        if samples.size == 0:
            raise ValueError("没有可编码的音频采样")
        with MediaEncoder.temporary_directory() as temporary:
            wav = Path(temporary) / "audio.wav"
            sf.write(wav, samples, sample_rate, subtype="PCM_16")
            MediaEncoder._ffmpeg([
                "-i", str(wav), "-vn", "-codec:a", "libmp3lame", "-q:a", "2", str(path),
            ])
        return MediaEncoder.probe(path)

    @staticmethod
    def write_mp4(
        images: list[Image.Image],
        destination: str | Path,
        audio_path: str | Path | None = None,
        seconds_per_image: float | list[float] = 4.0,
        fps: int = 24,
        transition_frames: int | list[int] = 0,
    ) -> dict:
        if not images:
            raise ValueError("视频至少需要一个图像分镜")
        if isinstance(seconds_per_image, (list, tuple)):
            if len(seconds_per_image) != len(images):
                raise ValueError("分场时长数量必须与图像分镜数量一致")
            durations = [float(value) for value in seconds_per_image]
        else:
            durations = [float(seconds_per_image)] * len(images)
        if any(not 0.01 <= value <= 60 for value in durations):
            raise ValueError("单帧时长必须位于 0.01 到 60 秒")
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        scene_count = len(images)
        if isinstance(transition_frames, int) and transition_frames < 0:
            raise ValueError("过渡帧数量不能为负数")
        if isinstance(transition_frames, list) and any(frame < 0 for frame in transition_frames):
            raise ValueError("过渡帧数量不能为负数")
        if transition_frames:
            expanded = []
            expanded_durations = []
            for index, image in enumerate(images):
                expanded.append(image)
                expanded_durations.append(durations[index])
                if index < len(images) - 1:
                    count = transition_frames if isinstance(transition_frames, int) else (
                        transition_frames[index] if index < len(transition_frames) else 6
                    )
                    expanded.extend(TemporalContinuityController.transition_frames(
                        image, images[index + 1], count
                    ))
                    expanded_durations.extend([durations[index]] * count)
            images = expanded
            durations = expanded_durations
        duration = sum(durations)
        dimensions = images[0].size
        if any(image.size != dimensions for image in images):
            raise ValueError("故事板各分镜尺寸不一致，未强制拉伸到统一画布")
        if audio_path:
            audio_duration = MediaEncoder.probe(audio_path)["duration_seconds"]
            duration = max(duration, audio_duration)
        with MediaEncoder.temporary_directory() as temporary:
            directory = Path(temporary)
            concat = directory / "slides.ffconcat"
            lines = ["ffconcat version 1.0"]
            for index, source in enumerate(images):
                image_path = directory / f"scene_{index}.png"
                source.convert("RGB").save(image_path, format="PNG")
                lines.extend([f"file '{image_path.as_posix()}'", f"duration {durations[index]}"])
            lines.append(f"file '{(directory / f'scene_{len(images) - 1}.png').as_posix()}'")
            concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
            arguments = [
                "-f", "concat", "-safe", "0", "-i", str(concat),
            ]
            if audio_path:
                arguments.extend(["-i", str(audio_path)])
            arguments.extend([
                "-vf", f"fps={fps},scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
                "-t", f"{duration:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            ])
            if audio_path:
                arguments.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-af", "apad"])
            arguments.extend(["-movflags", "+faststart", str(path)])
            MediaEncoder._ffmpeg(arguments)
        result = MediaEncoder.probe(path)
        result["transition_frames"] = transition_frames
        result.update({"width": dimensions[0] - dimensions[0] % 2, "height": dimensions[1] - dimensions[1] % 2, "fps": fps})
        return result

    @staticmethod
    def write_mp4_frames(
        frames: Iterable[np.ndarray], destination: str | Path, fps: int,
        frame_count: int, audio_path: str | Path | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> dict:
        if not 1 <= fps <= 60:
            raise ValueError("视频帧率必须位于 1 到 60")
        if not isinstance(frame_count, int) or isinstance(frame_count, bool) or frame_count < 1:
            raise ValueError("视频必须至少包含一帧")
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        video_duration = frame_count / fps
        audio_duration = MediaEncoder.probe(audio_path)["duration_seconds"] if audio_path else 0.0
        duration = max(video_duration, audio_duration)
        iterator = iter(frames)

        def convert(frame) -> tuple[np.ndarray, tuple[int, int]]:
            array = np.asarray(frame)
            if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
                raise ValueError(f"视频帧必须为 H×W×3 的 uint8 RGB 数组，实际为 {array.shape}/{array.dtype}")
            height, width = array.shape[:2]
            if not height or not width or height % 2 or width % 2:
                raise ValueError("H.264 视频帧宽高必须是非零偶数")
            return np.ascontiguousarray(array), (width, height)

        first, dimensions = convert(next(iterator, None))
        arguments = [
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{dimensions[0]}x{dimensions[1]}", "-framerate", str(fps), "-i", "pipe:0",
        ]
        if audio_path:
            arguments.extend(["-i", str(audio_path)])
        padding = max(0.0, duration - video_duration)
        arguments.extend([
            "-vf", f"tpad=stop_mode=clone:stop_duration={padding:.6f},fps={fps},format=yuv420p",
            "-t", f"{duration:.6f}", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        ])
        if audio_path:
            arguments.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-af", "apad"])
        else:
            arguments.append("-an")
        with MediaEncoder.temporary_directory() as temporary:
            output = Path(temporary) / "encoded.mp4"
            command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *arguments, str(output)]
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            actual_count = 0
            try:
                for index, frame in enumerate(chain((first,), iterator)):
                    array, size = convert(frame)
                    if size != dimensions:
                        raise ValueError(f"第 {index + 1} 帧尺寸发生变化：{size} != {dimensions}")
                    process.stdin.write(array.tobytes())
                    actual_count += 1
                    if progress and (actual_count == 1 or actual_count % (fps * 5) == 0 or actual_count == frame_count):
                        progress(f"编码视频帧 {actual_count}/{frame_count}")
                if actual_count != frame_count:
                    raise ValueError(f"视频帧数量不一致：预期 {frame_count}，实际 {actual_count}")
                process.stdin.close()
                error = process.stderr.read().decode("utf-8", errors="replace")
                return_code = process.wait()
                if return_code != 0:
                    raise RuntimeError(f"本地视频编码失败：{error[-2000:]}")
                output.replace(path)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                process.stdin.close()
                process.stderr.close()
        result = MediaEncoder.probe(path)
        if progress:
            progress("独立解码验证 MP4")
        encoded_count = 0
        for _ in MediaEncoder.read_mp4_frames([path]):
            encoded_count += 1
            if progress and encoded_count % (fps * 5) == 0:
                progress(f"已验证 {encoded_count} 个编码帧")
        result.update({
            "frame_count": encoded_count, "source_frame_count": actual_count,
            "fps": fps, "width": dimensions[0], "height": dimensions[1],
        })
        return result

    @staticmethod
    def interpolate_mp4(source: str | Path, output_fps: int = 24, preserve_pixels: bool = False) -> dict:
        path = Path(source)
        if not isinstance(output_fps, int) or isinstance(output_fps, bool) or not 1 <= output_fps <= 60:
            raise ValueError("插帧输出帧率必须是 1 到 60 的整数")
        source_info = MediaEncoder.probe(path)
        video_stream = next((stream for stream in source_info["streams"] if stream["type"] == "video"), None)
        if video_stream is None:
            raise ValueError("输入文件没有可插帧的视频流")
        source_fps = float(video_stream.get("fps") or 0)
        if abs(source_fps - output_fps) < 0.001:
            return {
                **source_info, "backend": "unchanged", "output_fps": output_fps,
                "source_fps": source_fps, "interpolation": "not_required",
            }
        frame_count = int(video_stream.get("frames") or 0)
        backend = "nearest_pixel_frame" if preserve_pixels else "ffmpeg_mci" if frame_count >= 3 else "ffmpeg_fps_conversion"
        filters = (
            f"fps={output_fps},"
            if preserve_pixels else
            f"minterpolate=fps={output_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
            if frame_count >= 3 else ""
        ) + f"tpad=stop_mode=clone:stop_duration=0.25,fps={output_fps},format=yuv420p"
        duration = float(source_info["duration_seconds"])
        with MediaEncoder.temporary_directory() as temporary:
            output = Path(temporary) / "interpolated.mp4"
            MediaEncoder._ffmpeg([
                "-i", str(path), "-vf", filters, "-t", f"{duration:.6f}",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-c:a", "copy", "-movflags", "+faststart", str(output),
            ])
            result = MediaEncoder.probe(output)
            count = sum(1 for _ in MediaEncoder.read_mp4_frames([output]))
            if not count:
                raise ValueError("插帧后视频没有可解码帧")
            output.replace(path)
        result.update({
            "path": str(path), "backend": backend, "output_fps": output_fps, "source_fps": source_fps,
            "frame_count": count, "native_frame_count": frame_count,
            "interpolation": "nearest_frame_pixel_art" if preserve_pixels else "motion_compensation_not_neural_rife" if frame_count >= 3 else "fps_conversion",
            "notice": "像素风保留原帧，不进行运动混合" if preserve_pixels else "本地 FFmpeg 插帧保持原时长并复制音轨；不生成新的语义细节，不冒充 RIFE 神经插帧。",
        })
        return result

    @staticmethod
    def read_mp4_frames(paths: Iterable[str | Path]) -> Iterable[np.ndarray]:
        for path in paths:
            with av.open(str(path)) as container:
                for frame in container.decode(video=0):
                    yield frame.to_ndarray(format="rgb24")

    @staticmethod
    def read_audio(
        path: str | Path, sample_rate: int = 44100, max_seconds: float | None = None,
    ) -> tuple[np.ndarray, int]:
        if max_seconds is not None and max_seconds <= 0:
            raise ValueError("音频读取时长必须为正数")
        maximum = int(sample_rate * max_seconds) if max_seconds is not None else None
        resampler = av.AudioResampler(format="fltp", rate=sample_rate)
        chunks = []
        collected = 0
        with av.open(str(path)) as container:
            for frame in container.decode(audio=0):
                for converted in resampler.resample(frame):
                    values = converted.to_ndarray()
                    if values.ndim > 1:
                        values = values.mean(axis=0)
                    chunks.append(np.asarray(values, dtype=np.float32).reshape(-1))
                    collected += len(values)
                    if maximum is not None and collected >= maximum:
                        break
                if maximum is not None and collected >= maximum:
                    break
        samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return (samples[:maximum] if maximum is not None else samples), sample_rate

    @staticmethod
    def mix_audio(
        voice_path: str | Path, destination: str | Path,
        soundtrack: dict | None = None, duration_seconds: float | None = None,
    ) -> dict:
        voice, rate = MediaEncoder.read_audio(voice_path)
        target = max(len(voice), int((duration_seconds or 0) * rate))
        voice = np.pad(voice, (0, max(0, target - len(voice))))[:target] if target else voice
        if soundtrack is not None:
            music = np.asarray(soundtrack["samples"], dtype=np.float32)
            if int(soundtrack["sample_rate"]) != rate:
                source_rate = int(soundtrack["sample_rate"])
                positions = np.arange(target) * source_rate / rate
                music = np.interp(positions, np.arange(len(music)), music).astype(np.float32)
            target = max(target, len(music))
            voice = np.pad(voice, (0, max(0, target - len(voice))))[:target]
            music = np.pad(music, (0, max(0, target - len(music))))[:target]
            if voice.ndim == 1 and music.ndim == 2:
                voice = voice[:, None]
            voice = voice + music * 0.28
        peak = float(np.max(np.abs(voice))) if voice.size else 0.0
        if peak > 0.98:
            voice = voice * (0.98 / peak)
        return MediaEncoder.write_mp3(voice.astype(np.float32), rate, destination)

    @staticmethod
    def probe(path: str | Path) -> dict:
        with av.open(str(path)) as container:
            return {
                "path": str(path), "format": container.format.name,
                "duration_seconds": float(container.duration / av.time_base) if container.duration else 0.0,
                "size_bytes": Path(path).stat().st_size,
                "streams": [
                    {
                        "type": stream.type, "codec": stream.codec_context.name,
                        "width": getattr(stream.codec_context, "width", None),
                        "height": getattr(stream.codec_context, "height", None),
                        "fps": float(stream.average_rate) if stream.type == "video" and getattr(stream, "average_rate", None) else None,
                        "frames": int(getattr(stream, "frames", 0) or 0) if stream.type == "video" else None,
                        "sample_rate": getattr(stream.codec_context, "sample_rate", None) if stream.type == "audio" else None,
                        "channels": getattr(stream.codec_context, "channels", None) if stream.type == "audio" else None,
                    }
                    for stream in container.streams
                ],
            }
