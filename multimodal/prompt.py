from __future__ import annotations

import json
from typing import Any

from multimodal.errors import MediaGenerationError


class StructuredMediaParser:
    IMAGE_KEYS = ("image_prompt", "imagePrompt", "visual_prompt", "image_description", "scene_image", "picture_prompt")
    NARRATION_KEYS = ("narration", "voiceover", "voice_over", "voice_text", "caption", "spoken_text", "narrative")
    MOTION_KEYS = ("motion_prompt", "motion", "action_prompt", "action", "camera_motion")

    @classmethod
    def parse_scenes(cls, text: str, count: int, prompt: str, visual_bible: str) -> tuple[list[dict[str, str]], list[str]]:
        try:
            payload, _ = json.JSONDecoder().raw_decode(text[cls._start(text):])
        except (json.JSONDecodeError, ValueError) as exc:
            raise MediaGenerationError(
                "MEDIA_JSON_INVALID",
                f"模型分镜 JSON 格式错误（{exc}）。原始输出已保存在项目 data/media 目录",
                "storyboard_parse",
            ) from exc
        raw_scenes = payload if isinstance(payload, list) else cls._scene_list(payload)
        warnings = []
        if not isinstance(raw_scenes, list):
            raw_scenes = []
            warnings.append("模型未返回 scenes 数组，使用明确标记的确定性分镜回退")
        scenes = []
        for index, raw in enumerate(raw_scenes[:count], 1):
            if not isinstance(raw, dict):
                warnings.append(f"分镜 {index} 不是对象，已替换为确定性分镜")
                scenes.append(cls._fallback_scene(prompt, visual_bible, index))
                warnings.append(f"分镜 {index} 使用确定性回退；未提供旁白时保持静音")
                continue
            image = cls._string(raw, cls.IMAGE_KEYS)
            narration = cls._string(raw, cls.NARRATION_KEYS)
            if not image:
                image = f"{visual_bible}. Scene {index}: {prompt}"
                warnings.append(f"分镜 {index} 缺少 image_prompt，已使用原创意与视觉设定")
            if not narration:
                narration = ""
                warnings.append(f"分镜 {index} 缺少 narration，保留静音而不朗读生成指令")
            motion = cls._string(raw, cls.MOTION_KEYS)
            if not motion:
                motion = f"{image}. Natural coherent movement; preserve subjects, setting and camera continuity."
            scenes.append({
                "image_prompt": image[:700], "narration": narration[:1200], "motion_prompt": motion[:900],
            })
        if len(scenes) > count:
            warnings.append("分镜数量超过要求，已按预定分镜卡截断")
        while len(scenes) < count:
            scenes.append(cls._fallback_scene(prompt, visual_bible, len(scenes) + 1))
            warnings.append("模型分镜数量不足，已用确定性分镜卡补齐；未提供旁白时保持静音，未补造新剧情")
        return scenes, warnings

    @staticmethod
    def prompt_text(text: str) -> str:
        stripped = text.strip()
        if not stripped.startswith("{"):
            return stripped
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
        if isinstance(payload, dict):
            for key in (*StructuredMediaParser.IMAGE_KEYS, "motion_prompt", "prompt", "optimized_prompt", "visual_bible", "visual_style", "text"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return stripped

    @staticmethod
    def narration_text(text: str) -> str:
        stripped = text.strip()
        if not stripped.startswith("{"):
            return stripped
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
        if isinstance(payload, dict):
            for key in (*StructuredMediaParser.NARRATION_KEYS, "text", "content"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return stripped

    @staticmethod
    def _start(text: str) -> int:
        positions = [index for index in (text.find("{"), text.find("[")) if index >= 0]
        if not positions:
            raise MediaGenerationError("MEDIA_JSON_INVALID", "模型没有返回可解析的 JSON 对象或数组", "storyboard_parse")
        return min(positions)

    @staticmethod
    def _scene_list(payload: dict[str, Any]) -> Any:
        for key in ("scenes", "storyboard", "shots", "video_scenes", "scene_list"):
            if isinstance(payload.get(key), list):
                return payload[key]
        return []

    @staticmethod
    def _string(scene: dict[str, Any], keys: tuple[str, ...]) -> str:
        for key in keys:
            value = scene.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _fallback_scene(prompt: str, visual_bible: str, index: int) -> dict[str, str]:
        action = "establish the setting and subjects" if index == 1 else "continue the same action while preserving identity"
        image = f"{visual_bible}. Scene {index}: {action}. {prompt}"[:700]
        return {
            "image_prompt": image,
            "narration": "",
            "motion_prompt": f"{image}. Natural coherent movement; preserve subjects, setting and camera continuity.",
            "planner_fallback": True,
        }
