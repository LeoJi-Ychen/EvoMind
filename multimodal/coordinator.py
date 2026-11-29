from __future__ import annotations

from pathlib import Path
from typing import Any

from models.base import BaseModel, ModelRequest


class MediaCoordinator:
    SHOT_GUIDES = {
        "shot_close_up": "close-up detailed subject, consistent facial features and jersey details",
        "shot_wide": "wide establishing shot, clear spatial layout, consistent scenery",
        "shot_tracking": "smooth tracking shot, coherent subject movement and stable identity",
        "shot_static": "static tripod composition, stable background and consistent subject placement",
        "shot_documentary": "documentary style, natural lighting, realistic anatomy and coherent motion",
        "shot_dreamlike": "dreamlike cinematic lighting, coherent fantasy setting and consistent characters",
    }
    VOICE_GUIDES = {
        "voice_calm": {"speed": 0.92, "pause_seconds": 0.24},
        "voice_bright": {"speed": 1.06, "pause_seconds": 0.14},
        "voice_serious": {"speed": 0.95, "pause_seconds": 0.22},
        "voice_warm": {"speed": 0.98, "pause_seconds": 0.19},
    }

    def __init__(self, model_directory: str | Path, enabled: bool = False) -> None:
        self.directory = Path(model_directory)
        self.enabled = enabled
        self.shot_model = self._load("shot_planner.pt") if enabled else None
        self.voice_model = self._load("prosody_planner.pt") if enabled else None
        self.transition_model = self._load("transition_planner.pt") if enabled else None

    def _load(self, filename: str) -> BaseModel | None:
        path = self.directory / filename
        if not path.is_file():
            return None
        from models.evolite import EvoLiteModel, EvoLiteSettings
        model = EvoLiteModel(EvoLiteSettings(checkpoint_path=path))
        model.initialize()
        model.load()
        return model

    def shot_plan(self, prompt: str) -> dict[str, Any]:
        if self.shot_model is None:
            return {"label": "unknown", "guide": "", "backend": "llm_storyboard"}
        prediction = self.shot_model.predict(ModelRequest(text=prompt))
        if prediction.intent not in self.SHOT_GUIDES:
            return {"label": "unknown", "guide": "", "backend": "llm_storyboard_fallback"}
        return {
            "label": prediction.intent, "guide": self.SHOT_GUIDES[prediction.intent],
            "confidence": prediction.confidence, "backend": "evolite_shot_planner",
        }

    def prosody_plan(self, text: str) -> dict[str, Any]:
        if self.voice_model is None:
            return {"label": "default", "speed": 1.0, "pause_seconds": 0.18, "backend": "default_tts"}
        prediction = self.voice_model.predict(ModelRequest(text=text))
        if prediction.intent not in self.VOICE_GUIDES:
            return {"label": "default", "speed": 1.0, "pause_seconds": 0.18, "backend": "default_tts_fallback"}
        return {
            "label": prediction.intent, **self.VOICE_GUIDES[prediction.intent],
            "confidence": prediction.confidence, "backend": "evolite_prosody_planner",
        }

    def transition_plan(self, score: Any) -> dict[str, Any]:
        if self.transition_model is None:
            return {"label": "transition_blend", "strength": 0.35, "frames": 6, "use_previous": True, "backend": "deterministic"}
        features = [
            float(score.luminance_ssim), float(score.mean_absolute_difference),
            float(score.histogram_correlation), 1.0, 0.0, 0.0, 0.0, 0.0,
        ]
        prediction = self.transition_model.predict_features(features)
        if prediction.intent == "transition_cut":
            return {"label": prediction.intent, "strength": 0.35, "frames": 0, "use_previous": False, "backend": "evolite_transition_planner"}
        if prediction.intent == "transition_regenerate":
            return {"label": prediction.intent, "strength": 0.65, "frames": 4, "use_previous": True, "backend": "evolite_transition_planner"}
        if prediction.intent == "transition_blend":
            return {"label": prediction.intent, "strength": 0.35, "frames": 6, "use_previous": True, "backend": "evolite_transition_planner"}
        return {"label": "transition_blend", "strength": 0.35, "frames": 6, "use_previous": True, "backend": "deterministic_fallback"}

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled, "directory": str(self.directory),
            "shot_planner_loaded": self.shot_model is not None,
            "prosody_planner_loaded": self.voice_model is not None,
            "transition_planner_loaded": self.transition_model is not None,
            "scope": "specialist_planning_not_full_diffusion_tts_or_video_foundation_models",
        }

    def close(self) -> None:
        for model in (self.shot_model, self.voice_model, self.transition_model):
            if model is not None:
                model.unload()
