from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent.types import TaskStatus
from learning.autonomous import AutonomousTrainingController
from learning.promotion import CandidatePromotionPolicy
from models.generative import GenerationResponse

from tests.helpers import AgentTestCase
from tests.test_v03_local_model import FakeLocalLanguageModel


class CreativeFakeModel(FakeLocalLanguageModel):
    architecture = "creative_fake"

    def generate(self, request):
        self.requests.append(request)
        kind = request.metadata.get("kind", "lyrics")
        role = request.system_prompt
        if "创作评审" in role:
            if kind == "lyrics":
                scores = [{"role": "意象与节奏", "score": 0.8}, {"role": "结构与语言", "score": 0.9}]
            else:
                scores = [{"role": "叙事与例证", "score": 0.8}, {"role": "结构与语言", "score": 0.9}]
            text = json.dumps({"scores": scores}, ensure_ascii=False)
        elif "创作策划" in role:
            text = "围绕主题展开，形成开端、发展和收束。"
        elif kind == "lyrics":
            text = (
                "[主歌]\n星光穿过安静的窗\n"
                "[副歌]\n我们向远方歌唱\n让微光照亮彼此方向"
            )
        else:
            text = (
                "微光中的坚持\n\n城市的清晨总在忙碌中到来，人们常常忽略微小的努力。"
                "然而，正是这些努力让生活逐渐改变。\n\n因此，我们应当珍惜每一次实践，"
                "在反思中前进，也让平凡的日子拥有清晰的方向。"
            )
        if "润色编辑" in role:
            text += "\n让微光继续延伸，照亮前行的脚步"
        return GenerationResponse(text, self.architecture, "stop", metadata={"local_only": True})


class CreativeWritingTests(AgentTestCase):
    def activate(self) -> None:
        self.agent.models.register("creative_fake", CreativeFakeModel)
        self.agent.switch_model("creative_fake")

    def test_embedded_cognitive_core_status(self) -> None:
        self.activate()
        status = self.agent.status()["cognitive_core"]
        self.assertEqual(status["name"], "EvoMind 认知核心")
        self.assertEqual(status["integration"], "embedded_local_cognitive_core")
        self.assertTrue(status["creative_writing"]["lyrics"])
        self.assertTrue(status["creative_writing"]["articles"])

    def test_lyrics_pipeline_returns_structured_song(self) -> None:
        self.activate()
        result = self.agent.run("写一首关于星空与希望的歌词")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertIn("主歌", result.output)
        self.assertIn("副歌", result.output)
        creative = result.metadata["creative"]
        self.assertEqual(creative["kind"], "lyrics")
        self.assertEqual(len(creative["drafts"]), 2)
        self.assertTrue(creative["revised"])
        self.assertIn("plan_parallel_drafts_critic_revision", creative["method"])

    def test_article_pipeline_returns_title_and_paragraphs(self) -> None:
        self.activate()
        result = self.agent.run("写一篇关于坚持与成长的文章")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertIn("微光中的坚持", result.output)
        self.assertGreaterEqual(len(result.output.split("\n\n")), 2)
        self.assertEqual(result.metadata["creative"]["kind"], "article")

    def test_rule_mode_does_not_fake_creative_model(self) -> None:
        result = self.agent.run("写一首关于春天的歌词")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("不伪造作品", result.output)

    def test_feedback_samples_are_counted_for_autonomous_training(self) -> None:
        result = self.agent.run("计算 2+2")
        self.agent.feedback(result.task_id, 5)
        self.agent.correct(result.task_id, "4")
        self.assertEqual(self.agent.experience.training_sample_count(), 2)


class AutonomousTrainingTests(AgentTestCase):
    def test_promotion_policy_rejects_smoke_and_incompatible_runtime(self) -> None:
        base = self.root / "model"
        smoke = {"status": "candidate_smoke_only", "independent_evaluation": False}
        decision = CandidatePromotionPolicy.evaluate(smoke, "local_transformers", base, base, True)
        self.assertFalse(decision["eligible"])
        report = {
            "status": "candidate_pending_approval", "independent_evaluation": True,
            "candidate_loss": 0.2, "baseline_loss": 0.4,
        }
        compatible = CandidatePromotionPolicy.evaluate(report, "local_transformers", base, base, True)
        self.assertTrue(compatible["eligible"])
        incompatible = CandidatePromotionPolicy.evaluate(report, "local_gguf", base, base, True)
        self.assertFalse(incompatible["eligible"])

    def test_controller_trains_once_for_same_sample_generation(self) -> None:
        trained = threading.Event()
        calls = []
        sample_path = self.root / "workspace" / "autonomous_training.jsonl"

        def export(path):
            Path(path).write_text("{}\n", encoding="utf-8")
            return 5

        def optimize(name, steps):
            calls.append((name, steps))
            trained.set()
            return {"status": "candidate_smoke_only", "output_directory": str(self.root / "candidate")}

        experience = SimpleNamespace(training_sample_count=lambda: 5, export_jsonl=export)
        agent = SimpleNamespace(
            experience=experience,
            config=SimpleNamespace(workspace_dir=sample_path.parent),
            optimize_weights=optimize,
            evaluate_candidate_promotion=lambda report: {"action": "keep_candidate_isolated"},
        )
        controller = AutonomousTrainingController(agent, True, 5, 4, self.root / "state.json")
        try:
            controller.notify()
            self.assertTrue(trained.wait(timeout=3))
            deadline = time.time() + 2
            while controller.status()["last_trained_sample_count"] != 5 and time.time() < deadline:
                time.sleep(0.02)
            self.assertEqual(len(calls), 1)
            controller.notify()
            time.sleep(0.1)
            self.assertEqual(len(calls), 1)
        finally:
            controller.close()


if __name__ == "__main__":
    unittest.main()
