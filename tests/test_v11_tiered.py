from __future__ import annotations

import unittest

from contexts.benchmark import ContextBenchmark
from contexts.tiered import TieredContextManager, TieredContextStore
from multimodal.long_text import LongTextProcessor
from multimodal.narrative import NarrativeWriter

from tests.helpers import AgentTestCase
from tests.test_v03_local_model import FakeLocalLanguageModel
from tests.test_v10_narrative import NarrativeFakeModel


class TieredContextTests(AgentTestCase):
    def test_store_cache_and_relevant_cold_retrieval(self) -> None:
        manager = TieredContextManager(TieredContextStore(self.root / "context.db"), warm_items=2, cold_matches=2)
        first = manager.add("narrative_scene", "林岚检查能源核心", "核心暂时稳定", {"scene": 1})
        second = manager.add("narrative_scene", "城市停电", "城市失去能源", {"scene": 2})
        manager.add("narrative_scene", "无关购物", "购物清单", {"scene": 3})
        working = manager.build("能源核心", "当前分场", "narrative_scene")
        self.assertLessEqual(len(working.warm_summaries), 2)
        self.assertTrue(working.cold_matches)
        self.assertEqual(working.metadata["strategy"], "gpu_hot_cpu_warm_disk_cold")
        self.assertEqual(manager.stats()["warm_cache_items"], 3)
        self.assertEqual(first, 1)
        self.assertEqual(second, 2)

    def test_hot_budget_truncates_instead_of_loading_everything(self) -> None:
        manager = TieredContextManager(TieredContextStore(self.root / "context.db"), hot_token_budget=4)
        working = manager.build("", "很长的内容" * 100)
        self.assertLessEqual(len(working.active_text), 40)
        self.assertIn("超出热上下文部分已留在温/冷存储", working.active_text)

    def test_hierarchical_reduce_uses_multiple_levels(self) -> None:
        model = FakeLocalLanguageModel()
        model.initialize()
        model.load()
        processor = LongTextProcessor(model, chunk_chars=10)
        result = processor.summarize("内容AAAA\n\n内容BBBB\n\n内容CCCC\n\n内容DDDD\n\n内容EEEE")
        self.assertGreaterEqual(result["reduce_calls"], 2)
        self.assertEqual(result["reduction_strategy"], "hierarchical_groups_of_four")

    def test_narrative_scenes_enter_tiered_memory(self) -> None:
        manager = TieredContextManager(TieredContextStore(self.root / "context.db"))
        result = NarrativeWriter(self.make_narrative_model(), tiered_context=manager).write("林岚修复曙光城能源核心", 2, "zh")
        self.assertEqual(len(result.scenes), 2)
        cold = manager.store.search("核心", "narrative_scene", 5)
        self.assertTrue(cold)

    def test_benchmark_selects_largest_passing_context(self) -> None:
        model = FakeLocalLanguageModel()
        model.initialize()
        model.load()
        report = ContextBenchmark(model, vram_limit_mb=100000).run([4096, 8192])
        self.assertEqual(report["selected_context_size"], 8192)
        self.assertEqual(len(report["measurements"]), 2)
        self.assertEqual(model.status()["state"], "unloaded")

    @staticmethod
    def make_narrative_model() -> NarrativeFakeModel:
        model = NarrativeFakeModel()
        model.initialize()
        model.load()
        return model


if __name__ == "__main__":
    unittest.main()
