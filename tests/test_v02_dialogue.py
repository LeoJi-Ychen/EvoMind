from __future__ import annotations

import threading
import time
import unittest

from agent.core import LocalAgent
from agent.types import TaskStatus
from reasoning.base import Insight, ReasoningContext, ThoughtModule
from reasoning.coordinator import ReasoningCoordinator

from tests.helpers import AgentTestCase


class ParallelProbeModule(ThoughtModule):
    def __init__(self, name: str, barrier: threading.Barrier, state: dict, lock: threading.Lock) -> None:
        self.name = name
        self.barrier = barrier
        self.state = state
        self.lock = lock

    def analyze(self, context: ReasoningContext) -> Insight:
        with self.lock:
            self.state["active"] += 1
            self.state["maximum"] = max(self.state["maximum"], self.state["active"])
        self.barrier.wait(timeout=2)
        time.sleep(0.03)
        with self.lock:
            self.state["active"] -= 1
        return Insight(self.name, "并行完成", 0.9)


class DialogueAndReasoningTests(AgentTestCase):
    def test_greeting_identity_and_parallel_analysis(self) -> None:
        greeting = self.agent.run("你好，很高兴和你交流")
        self.assertEqual(greeting.status, TaskStatus.SUCCESS, greeting.output)
        self.assertIn("你好", greeting.output)
        modules = greeting.metadata["reasoning"]["modules"]
        self.assertTrue({"language", "memory_association", "knowledge_association", "reflection", "risk"}.issubset(modules))
        identity = self.agent.run("你是谁？")
        self.assertIn("不是大语言模型", identity.output)

    def test_modules_actually_run_in_parallel(self) -> None:
        barrier = threading.Barrier(3)
        state = {"active": 0, "maximum": 0}
        lock = threading.Lock()
        modules = [ParallelProbeModule(f"probe_{index}", barrier, state, lock) for index in range(3)]
        coordinator = ReasoningCoordinator(modules, max_workers=3, module_timeout_seconds=3)
        try:
            thought = coordinator.think(ReasoningContext("测试"))
        finally:
            coordinator.close()
        self.assertEqual(state["maximum"], 3)
        self.assertEqual(len(thought.insights), 3)
        self.assertFalse(thought.warnings)

    def test_dialogue_answers_from_local_knowledge_with_source(self) -> None:
        self.agent.knowledge.add("光合作用", "植物利用光能合成有机物，并释放氧气。", "生物", "test://biology")
        result = self.agent.run("什么是光合作用？")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertIn("植物利用光能", result.output)
        self.assertIn("test://biology", result.output)
        self.assertIn("相关度", result.output)

    def test_unanswerable_question_is_honest(self) -> None:
        result = self.agent.run("为什么量子引力实验如此困难？")
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertIn("没有足够的本地依据", result.output)
        self.assertIn("联网默认关闭", result.output)

    def test_all_dialogue_is_saved_and_compressed_without_deleting_raw_events(self) -> None:
        self.agent.conversation.compress_threshold = 6
        self.agent.conversation.keep_recent = 2
        for index in range(4):
            result = self.agent.run(f"第{index}轮普通交流")
            self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        stats = self.agent.conversation.stats()
        self.assertEqual(stats["events"], 8)
        self.assertGreaterEqual(stats["compressed_events"], 4)
        self.assertGreaterEqual(stats["summaries"], 1)
        self.assertTrue(any("第0轮普通交流" in item["content"] for item in self.agent.conversation.search("第0轮")))
        self.assertIn("原始事件保留", self.agent.conversation.summaries()[0]["content"])

    def test_conversation_survives_restart(self) -> None:
        first_session = self.agent.conversation.session_id
        self.agent.run("这是重启前的对话内容")
        self.restart()
        self.assertNotEqual(self.agent.conversation.session_id, first_session)
        self.assertTrue(self.agent.conversation.search("重启前的对话内容"))

    def test_positive_feedback_derives_persistent_composite_module(self) -> None:
        result = self.agent.run("你好")
        feedback = self.agent.feedback(result.task_id, 5, "并行分析有用")
        derived = feedback.get("derived_thought_module")
        self.assertIsNotNone(derived)
        self.assertTrue(derived["enabled"])
        self.restart()
        self.assertTrue(any(item["id"] == derived["id"] for item in self.agent.thought_modules.list()))
        next_result = self.agent.run("你好")
        self.assertTrue(any(name.startswith("derived:") for name in next_result.metadata["reasoning"]["modules"]))

    def test_learning_candidates_detect_conflicts_and_require_review(self) -> None:
        first = self.agent.learn("天空是蓝色")["candidate"]
        second = self.agent.learn("天空是绿色")["candidate"]
        self.assertEqual(first["status"], "candidate")
        self.assertEqual(second["status"], "needs_review")
        self.assertEqual(self.agent.learner.get(first["id"])["status"], "needs_review")
        with self.assertRaises(ValueError):
            self.agent.learner.accept(first["id"])
        verification = self.agent.review_learning()["verification"]
        self.assertEqual(verification["checked_candidates"], 2)
        self.assertEqual(len(verification["conflicts"]), 2)

    def test_manual_accept_promotes_candidate_to_knowledge(self) -> None:
        candidate = self.agent.learn("本地项目代号是Orion")["candidate"]
        self.assertEqual(candidate["status"], "candidate")
        accepted = self.agent.learner.accept(candidate["id"])
        self.assertEqual(accepted["status"], "verified")
        knowledge = self.agent.knowledge.search("Orion")
        self.assertEqual(len(knowledge), 1)
        self.assertEqual(knowledge[0]["source"], f"learning://candidate/{candidate['id']}")
        self.assertEqual(self.agent.experience.training_sample_count(), 1)

    def test_authority_and_independent_sources_do_not_auto_promote_by_default(self) -> None:
        first = self.agent.learn("水的化学式是H2O")["candidate"]
        second = self.agent.learner.propose(
            "水的化学式是H2O", source_type="web", source_ref="example.edu/article",
            url="https://example.edu/article", has_citations=True,
        )["candidate"]
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(second["independent_sources"], 2)
        self.assertGreaterEqual(second["authority_score"], 0.65)
        self.assertEqual(second["status"], "candidate")
        self.assertTrue(second["metadata"]["authority_reasons"])

    def test_new_conflict_marks_promoted_knowledge_for_review(self) -> None:
        candidate = self.agent.learn("项目状态是稳定")["candidate"]
        self.agent.learner.accept(candidate["id"])
        item = self.agent.knowledge.search("项目状态")[0]
        self.assertNotIn("待复核", item["tags"])
        self.agent.learn("项目状态是不稳定")
        reviewed = self.agent.knowledge.search("项目状态")[0]
        self.assertIn("待复核", reviewed["tags"])

    def test_learning_rechecks_past_calculations_and_writes_reflection(self) -> None:
        self.agent.run("计算 9*9")
        learned = self.agent.learn("测试答案是81")
        self.assertEqual(learned["verification"]["calculation_errors"], [])
        self.assertGreaterEqual(learned["verification"]["checked_candidates"], 1)
        self.assertIn("task_status", learned["reflection"])


if __name__ == "__main__":
    unittest.main()
