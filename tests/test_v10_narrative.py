from __future__ import annotations

import json
import unittest

import numpy as np

from multimodal.narrative import NarrativePlanner, NarrativeWriter
from perception.semantic import SemanticAnalysis
from decision.semantic_policy import SemanticPolicy
from multimodal.narrative_audio import NarrativeAudioProducer
from multimodal.studio import MediaStudio
from multimodal.hub import SpecialistModelHub
from models.generative import GenerationResponse
from tools.media_tools import AudioBookGenerateTool, NarrativeWriteTool
from tools.base import ToolContext
from tools.security import PathPolicy

from tests.helpers import AgentTestCase
from tests.test_v03_local_model import FakeLocalLanguageModel


class NarrativeFakeModel(FakeLocalLanguageModel):
    def generate(self, request):
        purpose = request.metadata.get("purpose")
        language = request.metadata.get("language", "zh")
        if purpose == "narrative_bible_plan":
            chinese = language == "zh"
            character = "林岚" if chinese else "Mira"
            location = "曙光城" if chinese else "Neo Harbor"
            scenes = []
            for index in (1, 2):
                scenes.append({
                    "scene_id": index, "title": f"第{index}场",
                    "purpose": "建立人物" if index == 1 else "解决冲突",
                    "time": "第一天" if index == 1 else "第二天",
                    "location": location, "characters": [character],
                    "actions": "林岚检查能量核心" if index == 1 else "林岚修复能量核心",
                    "entry_state": "核心不稳定", "exit_state": "核心暂时稳定" if index == 1 else "核心恢复",
                    "required_details": ["蓝色光环"], "forbidden_contradictions": ["改变人物身份"],
                    "narration_notes": "平静叙述",
                })
            payload = {
                "title": "奇点之城", "premise": "能量核心即将失控", "language": language,
                "characters": [{"name": character, "role": "工程师", "identity": "冷静、短发、蓝眼睛"}],
                "locations": [{"name": location, "spatial_rules": "城市中央固定能源塔"}],
                "timeline": "第一天到第二天", "style": "第三人称科幻",
                "constraints": ["林岚始终是工程师", "能源塔位置不变"], "scenes": scenes,
            }
            return GenerationResponse(json.dumps(payload, ensure_ascii=False), self.architecture)
        if purpose == "narrative_scene_write":
            text = "林岚在曙光城的能源塔内检查蓝色光环，随后稳住核心。" if request.metadata["scene_id"] == 1 else "第二天，林岚再次来到能源塔，完成修复。"
            if language == "en":
                text = "Mira checks the blue halo inside Neo Harbor's energy tower and stabilizes the core." if request.metadata["scene_id"] == 1 else "On the second day, Mira returns to the tower and completes the repair."
            return GenerationResponse(text, self.architecture)
        if purpose == "narrative_scene_review":
            return GenerationResponse('{"consistent":true,"revision_required":false,"issues":[]}', self.architecture)
        if purpose == "narrative_final_review":
            return GenerationResponse('{"consistent":true,"issues":[],"summary":"人物、地点与动作一致"}', self.architecture)
        return GenerationResponse("unused", self.architecture)


class FakeTTS:
    def __init__(self) -> None:
        self.sample_rate = 16000
        self.texts = []

    def synthesize(self, text: str):
        self.texts.append(text)
        return np.full(1600, 0.01, dtype=np.float32), self.sample_rate


class NarrativeTests(AgentTestCase):
    def make_model(self) -> NarrativeFakeModel:
        model = NarrativeFakeModel()
        model.initialize()
        model.load()
        return model

    def test_plan_and_write_keeps_character_location_and_state(self) -> None:
        result = NarrativeWriter(self.make_model()).write("林岚修复曙光城能源核心", 2, "zh")
        self.assertEqual(len(result.scenes), 2)
        self.assertIn("林岚", result.text)
        self.assertIn("曙光城", result.text)
        self.assertEqual(result.scenes[1].state["exit_state"], "核心恢复")
        self.assertTrue(result.final_review["consistent"])

    def test_english_narrative_uses_english_scene(self) -> None:
        result = NarrativeWriter(self.make_model()).write("Mira repairs the energy tower in Neo Harbor", 2, "en")
        self.assertIn("Mira", result.text)
        self.assertIn("Neo Harbor", result.text)

    def test_plan_accepts_multiple_defined_locations(self) -> None:
        planner = NarrativePlanner(self.make_model())
        plan = planner.plan("林岚修复曙光城能源核心", 2, "zh")
        plan.locations.append({"name": "城市主广场", "spatial_rules": "广场位于能源塔外"})
        plan.scenes[1].location = "曙光城 & 城市主广场"
        planner._validate_plan(plan)

    def test_canonical_context_fills_missing_named_location(self) -> None:
        writer = NarrativeWriter(self.make_model())
        plan = writer.planner.plan("林岚修复曙光城能源核心", 2, "zh")
        review = {}
        text = writer._with_canonical_context(plan, "只有控制室内部，没有城市名", review)
        self.assertIn("曙光城", text)
        self.assertTrue(review["canonical_context_added"])

    def test_structured_narrative_is_routed_to_narrative_tool(self) -> None:
        analysis = SemanticAnalysis(
            "写剧本 林岚修复能源核心", primary_intent="creative",
            confidence=0.96, creative_kind="narrative",
        )
        response = SemanticPolicy({}).route(analysis, ["narrative_write"])
        self.assertEqual(response.intent, "tool:narrative_write")
        self.assertEqual(response.parameters["scenes"], 4)

    def test_instruction_entity_extraction_does_not_include_location_in_name(self) -> None:
        planner = NarrativePlanner(self.make_model())
        plan = planner.plan("工程师林岚在曙光城修复能源核心，第二天城市停电", 2, "zh")
        names = {item["name"] for item in plan.characters}
        self.assertIn("林岚", names)
        self.assertNotIn("林岚在曙", names)

    def test_plan_rejects_undefined_character(self) -> None:
        planner = NarrativePlanner(self.make_model())
        plan = planner.plan("林岚修复曙光城能源核心", 2, "zh")
        plan.scenes[0].characters.append("陌生人")
        with self.assertRaises(ValueError):
            planner._validate_plan(plan)

    def test_audio_book_contains_chapters_and_same_scene_text(self) -> None:
        writer = NarrativeWriter(self.make_model())
        tts = FakeTTS()
        producer = NarrativeAudioProducer(writer, tts)
        path = self.root / "workspace" / "story.mp3"
        result = producer.produce("林岚修复曙光城能源核心", path, 2, "zh")
        chapters = json.loads((self.root / "workspace" / "story.chapters.json").read_text(encoding="utf-8"))["chapters"]
        self.assertEqual(len(chapters), 2)
        self.assertEqual(chapters[0]["start_seconds"], 0)
        self.assertGreater(chapters[1]["start_seconds"], chapters[0]["start_seconds"])
        self.assertEqual(len(tts.texts), 2)
        self.assertIn("林岚", chapters[0]["text"])
        self.assertEqual(result["production"], "shared_narrative_bible_scene_audio")

    def test_narrative_tools_write_text_plan_and_audio(self) -> None:
        model = self.make_model()
        studio = MediaStudio(SpecialistModelHub(lambda: False, lambda: None), lambda: model, self.root / "image", self.root / "tts")
        studio.tts_loader = lambda: FakeTTS()
        context = ToolContext(confirm=lambda message: True)
        writer = NarrativeWriteTool(PathPolicy(self.root / "workspace", [self.root / "workspace"]), lambda: model)
        written = writer.run({"prompt": "林岚修复能源核心", "scenes": 2, "path": "story.md"}, context)
        self.assertTrue(written.success, written.error)
        self.assertTrue((self.root / "workspace" / "story.md").is_file())
        self.assertTrue((self.root / "workspace" / "story.plan.json").is_file())
        audiobook = AudioBookGenerateTool(writer.policy, lambda: model, studio)
        produced = audiobook.run({"prompt": "林岚修复能源核心", "scenes": 2, "path": "book.mp3"}, context)
        self.assertTrue(produced.success, produced.error)
        self.assertTrue((self.root / "workspace" / "book.chapters.json").is_file())


if __name__ == "__main__":
    unittest.main()
