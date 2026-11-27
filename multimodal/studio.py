from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from models.generative import BaseGenerativeModel, GenerationRequest
from models.router import extract_json_object
from multimodal.audio import MeloTTSSynthesizer
from multimodal.continuity import TemporalContinuityController
from multimodal.encoder import MediaEncoder
from multimodal.hub import SpecialistModelHub
from multimodal.imagegen import StableDiffusionImageGenerator, StableDiffusionImg2ImgGenerator, clip_prompt
from multimodal.language import matches_language, target_language


class MediaStudio:
    def __init__(
        self,
        hub: SpecialistModelHub,
        model_provider: Callable[[], BaseGenerativeModel],
        image_model_path: str | Path,
        tts_model_path: str | Path,
        continuity_strength: float = 0.35,
        transition_frames: int = 6,
    ) -> None:
        self.hub = hub
        self.model_provider = model_provider
        self.image_model_path = Path(image_model_path)
        self.tts_model_path = Path(tts_model_path)
        self.continuity_strength = continuity_strength
        self.transition_frames = transition_frames
        self.continuity = TemporalContinuityController()

    def generate_image(self, prompt: str, destination: Path, steps: int = 12) -> dict:
        optimized = self.model_provider().generate(GenerationRequest(
            prompt=f"把以下图像创意改写为简洁、具体的英文 Stable Diffusion 提示词，突出主体、构图、光线和风格：{prompt}",
            system_prompt=(
                "你是奇点的视觉提示词优化器。所有词必须是英文单词，严禁中文、拼音或中英混合。"
                "抽象“奇点”优先描述为 a glowing black hole with a bright accretion ring。"
            ),
            max_tokens=180, temperature=0.0, seed=42,
            metadata={"purpose": "image_prompt_optimization"},
        )).text.strip()
        if re.search(r"[\u4e00-\u9fff]", optimized):
            optimized = self.model_provider().generate(GenerationRequest(
                prompt=f"把以下内容完整翻译为英文，只保留英文单词，严禁中文和拼音：{optimized}",
                system_prompt="You are an English-only translator. Output English words only.",
                max_tokens=180, temperature=0.0, seed=43,
                metadata={"purpose": "image_prompt_english_only"},
            )).text.strip()
        if not optimized or re.search(r"[\u4e00-\u9fff]", optimized):
            raise ValueError("无法生成纯英文视觉提示词")
        negative = "text, watermark, logo, blurry, low quality, deformed"
        if not re.search(r"人物|女孩|男孩|男人|女人|person|people|human|portrait", prompt, re.IGNORECASE):
            negative += ", people, person, human, portrait, face"
        result = self.hub.run(
            "image_generation", lambda: StableDiffusionImageGenerator(self.image_model_path).load(),
            lambda model: model.generate(optimized, destination, steps=steps, negative_prompt=negative),
        )
        result["optimized_prompt"] = optimized
        result["negative_prompt"] = negative
        return result

    def tts_loader(self) -> MeloTTSSynthesizer:
        return MeloTTSSynthesizer(self.tts_model_path).load()

    def generate_audio(self, text: str, destination: Path, speed: float = 1.0) -> dict:
        def produce(model: MeloTTSSynthesizer) -> dict:
            samples, rate = model.synthesize(text, speed)
            return MediaEncoder.write_mp3(samples, rate, destination)
        return self.hub.run("speech_synthesis", self.tts_loader, produce)

    def generate_video(
        self,
        prompt: str,
        destination: Path,
        scene_count: int = 2,
        seconds_per_scene: float = 4.0,
        image_steps: int = 10,
    ) -> dict:
        if not 1 <= scene_count <= 64 or scene_count * seconds_per_scene > 7200:
            raise ValueError("视频分镜数或总时长超过限制（最多64分镜/7200秒）")
        if not 4 <= image_steps <= 50:
            raise ValueError("图像生成步数必须位于 4 到 50，正式使用建议至少 10 步")
        language = target_language(prompt)
        visual_bible = self._visual_bible(prompt, language)
        scenes = self._storyboard_batches(prompt, scene_count, visual_bible, language)
        output_directory = destination.parent / destination.stem
        output_directory.mkdir(parents=True, exist_ok=True)
        image_paths, continuity_scores = self._generate_scene_images(
            scenes, visual_bible, output_directory, image_steps
        )
        narration = "\n".join(scene["narration"] for scene in scenes)
        narration = self._localize_narration(narration, language)
        audio_path = output_directory / "narration.mp3"
        self.generate_audio(narration, audio_path)
        from PIL import Image
        images = [Image.open(path).convert("RGB") for path in image_paths]
        try:
            media = MediaEncoder.write_mp4(
                images, destination, audio_path, seconds_per_scene,
                transition_frames=self.transition_frames,
            )
        finally:
            for image in images:
                image.close()
        media.update({
            "production": "narrated_storyboard_img2img_continuity",
            "scene_count": len(scenes), "scenes": scenes, "narration": narration,
            "narration_language": language, "visual_bible": visual_bible,
            "continuity": {
                "mode": "previous_frame_img2img" if len(scenes) > 1 else "single_scene",
                "strength": self.continuity_strength,
                "transition_frames": self.transition_frames,
                "scores": continuity_scores,
            },
            "notice": "这是分镜图像、末帧延续与旁白合成视频，不是原生连续动态视频模型输出。",
        })
        return media

    def _generate_scene_images(
        self, scenes: list[dict[str, str]], visual_bible: str, directory: Path, steps: int
    ) -> tuple[list[Path], list[dict[str, Any]]]:
        if not scenes:
            raise ValueError("没有可生成的分镜")
        first_path = directory / "scene_1.png"
        self.hub.run(
            "image_generation", lambda: StableDiffusionImageGenerator(self.image_model_path).load(),
            lambda model: model.generate(
                self._scene_prompt(scenes[0], visual_bible), first_path, steps=steps, seed=43,
            ),
        )
        paths = [first_path]
        scores: list[dict[str, Any]] = []
        history = [self._read_image(first_path)]
        for index, scene in enumerate(scenes[1:], 2):
            reference = self.continuity.reference_frame(history)
            destination = directory / f"scene_{index}.png"
            self.hub.run(
                "image_continuation", lambda: StableDiffusionImg2ImgGenerator(self.image_model_path).load(),
                lambda model: model.generate_continuation(
                    self._scene_prompt(scene, visual_bible), reference, destination,
                    strength=self.continuity_strength, steps=steps, seed=42 + index,
                ),
            )
            candidate = self._read_image(destination)
            scores.append({"from_scene": index - 1, "to_scene": index, **self.continuity.compare(reference, candidate).to_dict()})
            paths.append(destination)
            history = [*history[-2:], candidate]
        return paths, scores

    def _visual_bible(self, prompt: str, language: str) -> str:
        response = self.model_provider().generate(GenerationRequest(
            prompt=(
                f"为以下视频建立简洁视觉设定表，固定主体外观、场景、时间、色调、镜头风格和必须保持的元素：{prompt}\n"
                "输出英文短句，禁止添加与创意冲突的新角色。"
            ),
            system_prompt="You are Singularity's visual continuity director. Output only an English visual bible.",
            max_tokens=220, temperature=0.2, seed=42,
            metadata={"purpose": "video_visual_bible", "language": language},
        ))
        bible = response.text.strip()
        if not bible:
            raise ValueError("视觉设定表为空")
        return bible[:1000]

    def _storyboard_batches(
        self, prompt: str, count: int, visual_bible: str, language: str
    ) -> list[dict[str, str]]:
        scenes = []
        for start in range(0, count, 4):
            batch_count = min(4, count - start)
            scenes.extend(self._storyboard(prompt, batch_count, start + 1, count, visual_bible, language))
        if len(scenes) != count:
            raise ValueError("分批分镜数量不一致")
        return scenes

    def _storyboard(
        self, prompt: str, count: int, start: int, total: int, visual_bible: str, language: str
    ) -> list[dict[str, str]]:
        narration_rule = "narration 必须是自然中文" if language == "zh" else "narration must be natural English"
        response = self.model_provider().generate(GenerationRequest(
            prompt=(
                f"把以下创意拆成第 {start} 到第 {start + count - 1} 个分镜（全片共 {total} 个）：{prompt}\n"
                f"本批必须有 {count} 个连续分镜，并保持视觉设定不变：{visual_bible}\n"
                f"每个分镜包含英文 image_prompt 和 narration；{narration_rule}。"
                "只输出 {\"scenes\":[{\"image_prompt\":\"...\",\"narration\":\"...\"}]}"
            ),
            system_prompt="你是奇点的视听分镜导演，场景、主体和镜头风格必须连续，剧情可以推进。",
            max_tokens=700, temperature=0.45, seed=42 + start,
            metadata={"purpose": "video_storyboard", "language": language},
        ))
        payload = extract_json_object(response.text)
        scenes = payload.get("scenes", [])
        if len(scenes) != count:
            raise ValueError("模型分镜数量不符合要求")
        normalized = []
        for scene in scenes:
            image_prompt = str(scene.get("image_prompt", "")).strip()
            narration = str(scene.get("narration", "")).strip()
            if not image_prompt or not narration:
                raise ValueError("分镜缺少图像提示或旁白")
            normalized.append({"image_prompt": image_prompt[:700], "narration": narration[:1200]})
        return normalized

    @staticmethod
    def _scene_prompt(scene: dict[str, str], visual_bible: str) -> str:
        guide = " ".join(visual_bible.split()[:15])
        scene_prompt = " ".join(scene["image_prompt"].split()[:30])
        return clip_prompt(f"{guide}. Next scene: {scene_prompt}")

    def _localize_narration(self, narration: str, language: str) -> str:
        if matches_language(narration, language):
            return narration
        if language == "zh":
            instruction, system = f"将以下视频旁白翻译为自然、简洁的中文，只输出中文旁白：{narration}", "你是奇点的中文旁白编辑，必须输出自然中文，不解释。"
        else:
            instruction, system = f"Translate this narration into natural concise English only: {narration}", "You are Singularity's English narration editor. Output natural English only."
        return self.model_provider().generate(GenerationRequest(
            prompt=instruction, system_prompt=system,
            max_tokens=700, temperature=0.1, seed=42,
            metadata={"purpose": "narration_language_localization", "language": language},
        )).text.strip()

    @staticmethod
    def _read_image(path: Path):
        from PIL import Image
        with Image.open(path) as image:
            return image.convert("RGB")
