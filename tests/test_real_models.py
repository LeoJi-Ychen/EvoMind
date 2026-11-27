from __future__ import annotations

import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from models.generative import GenerationRequest
from models.local_gguf import GGUFSettings, LocalGGUFModel
from models.local_server import LlamaServerSettings, LocalLlamaServerModel
from models.local_transformers import HFSettings, LocalTransformersModel


ROOT = Path(__file__).resolve().parents[1]
RUN_REAL = os.environ.get("LOCALAI_RUN_REAL_MODEL_TESTS") == "1"
GGUF = ROOT / "checkpoints" / "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
HF = ROOT / "checkpoints" / "Qwen2.5-0.5B-Instruct"


@unittest.skipUnless(RUN_REAL and GGUF.is_file(), "需要显式启用真实模型测试和完整 GGUF 权重")
class RealGGUFTests(unittest.TestCase):
    def test_load_and_generate_without_network(self) -> None:
        model = LocalGGUFModel(GGUFSettings(GGUF, context_size=2048, gpu_layers=-1, threads=8, max_tokens=32))
        model.initialize()
        model.load()
        try:
            with patch("socket.create_connection", side_effect=AssertionError("推理不应联网")), patch.object(
                socket.socket, "connect", side_effect=AssertionError("推理不应联网")
            ):
                response = model.generate(GenerationRequest(
                    "请用一句中文回答：什么是本地推理？",
                    system_prompt="你是奇点，回答简洁。",
                    max_tokens=32, temperature=0.1, seed=42,
                ))
            self.assertTrue(response.text)
            self.assertTrue(response.metadata["local_only"])
        finally:
            model.unload()


@unittest.skipUnless(RUN_REAL and (HF / "config.json").is_file(), "需要显式启用真实模型测试和 HF 训练权重")
class RealLoRATrainingTests(unittest.TestCase):
    def test_one_step_candidate_weight_optimization(self) -> None:
        from learning.weight_training import LoRAWeightTrainer, WeightTrainingConfig
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            samples = root / "samples.jsonl"
            samples.write_text(json.dumps({
                "input_text": "计算 2+2，只输出数字", "expected_output": "4",
            }, ensure_ascii=False) + "\n", encoding="utf-8")
            trainer = LoRAWeightTrainer(WeightTrainingConfig(
                base_model_path=HF, samples_path=samples,
                output_directory=root / "candidate", max_length=96,
                max_steps=1, lora_rank=4, lora_alpha=8,
            ))
            with patch("socket.create_connection", side_effect=AssertionError("训练不应联网")), patch.object(
                socket.socket, "connect", side_effect=AssertionError("训练不应联网")
            ):
                report = trainer.train()
            self.assertTrue(report["parameters_changed"])
            self.assertEqual(report["status"], "candidate_smoke_only")
            self.assertGreater(report["trainable_parameter_count"], 0)
            self.assertTrue((root / "candidate" / "adapter_model.safetensors").is_file())
            self.assertFalse(report["independent_evaluation"])
            candidate = LocalTransformersModel(HFSettings(HF, adapter_path=root / "candidate", max_tokens=8))
            candidate.initialize()
            candidate.load()
            try:
                self.assertEqual(candidate.status()["adapter_path"], str(root / "candidate"))
                with patch("socket.create_connection", side_effect=AssertionError("候选推理不应联网")):
                    candidate.generate(GenerationRequest("计算 2+2，只输出数字", max_tokens=8, temperature=0.0))
            finally:
                candidate.unload()


@unittest.skipUnless(RUN_REAL and GGUF.is_file(), "需要显式启用真实创作测试和完整 GGUF 权重")
class RealCreativeWritingTests(unittest.TestCase):
    def test_lyrics_and_article_with_embedded_core(self) -> None:
        from agent.core import LocalAgent
        from tests.helpers import make_config
        with tempfile.TemporaryDirectory() as temporary:
            config = make_config(
                Path(temporary), model_type="local_gguf", local_model_path=str(GGUF),
                local_context_size=2048, creative_max_tokens=512,
                autonomous_training_enabled=False,
            )
            agent = LocalAgent(config)
            try:
                lyrics = agent.run("写一首关于星空与希望的歌词，包含主歌和副歌")
                self.assertEqual(lyrics.status.value, "success", lyrics.output)
                self.assertEqual(lyrics.metadata["creative"]["kind"], "lyrics")
                self.assertRegex(lyrics.output, "主歌|副歌")
                article = agent.run("写一篇关于学习与成长的文章")
                self.assertEqual(article.status.value, "success", article.output)
                self.assertEqual(article.metadata["creative"]["kind"], "article")
                self.assertGreater(len(article.output), 100)
            finally:
                agent.close()


@unittest.skipUnless(RUN_REAL and GGUF.is_file(), "需要显式启用真实语义预处理测试和完整 GGUF 权重")
class RealSemanticPreprocessingTests(unittest.TestCase):
    def test_natural_math_repeat_and_reference_memory(self) -> None:
        from agent.core import LocalAgent
        from tests.helpers import make_config
        with tempfile.TemporaryDirectory() as temporary:
            config = make_config(
                Path(temporary), model_type="local_gguf", local_model_path=str(GGUF),
                local_context_size=2048, semantic_preprocessing_enabled=True,
                management_rules_path=str(ROOT / "configs" / "management_rules.json"),
                autonomous_training_enabled=False,
            )
            agent = LocalAgent(config)
            try:
                first = agent.run("请帮我将八和九相加")
                self.assertEqual(first.status.value, "success", first.output)
                self.assertIn("17", first.output)
                self.assertEqual(first.metadata["semantic_analysis"]["primary_intent"], "calculate")
                repeated = agent.run("再算一次")
                self.assertEqual(repeated.status.value, "success", repeated.output)
                self.assertIn("17", repeated.output)
                remembered = agent.run("把它记住")
                self.assertEqual(remembered.status.value, "success", remembered.output)
                self.assertTrue(agent.long_term.search("17"))
            finally:
                agent.close()


@unittest.skipUnless(RUN_REAL and GGUF.is_file(), "需要显式启用模型主导规划测试和完整 GGUF 权重")
class RealModelDominantTests(unittest.TestCase):
    def test_model_plan_evaluation_and_memory_summary(self) -> None:
        from agent.core import LocalAgent
        from tests.helpers import make_config
        with tempfile.TemporaryDirectory() as temporary:
            config = make_config(
                Path(temporary), model_type="local_gguf", local_model_path=str(GGUF),
                local_context_size=2048, semantic_preprocessing_enabled=True,
                model_planning_enabled=True, model_evaluation_enabled=True,
                model_memory_summary_enabled=True,
                management_rules_path=str(ROOT / "configs" / "management_rules.json"),
                autonomous_training_enabled=False,
            )
            agent = LocalAgent(config)
            agent.conversation.compress_threshold = 4
            agent.conversation.keep_recent = 2
            try:
                first = agent.run("请把五和六相加，然后把这个结果保存到记忆里")
                self.assertEqual(first.status.value, "success", first.output)
                self.assertEqual(len(first.steps), 2)
                self.assertEqual(first.metadata["model_plan"]["mode"], "execute")
                second = agent.run("请把五和六相加，然后把这个结果保存到记忆里")
                self.assertEqual(second.status.value, "success", second.output)
                self.assertTrue(second.metadata.get("model_memory_summary", {}).get("applied"))
                self.assertEqual(agent.conversation.stats()["events"], 4)
                self.assertTrue(agent.conversation.summaries())
            finally:
                agent.close()


@unittest.skipUnless(RUN_REAL and (ROOT / "checkpoints" / "Qwen3-8B-GGUF" / "Qwen3-8B-Q4_K_M.gguf").is_file(), "需要真实 Qwen3-8B 候选权重")
class RealQwen3Tests(unittest.TestCase):
    def test_qwen3_local_generation(self) -> None:
        model = LocalLlamaServerModel(LlamaServerSettings(
            ROOT / "checkpoints" / "llama-b12803" / "llama-server.exe",
            ROOT / "checkpoints" / "Qwen3-8B-GGUF" / "Qwen3-8B-Q4_K_M.gguf",
            context_size=2048, gpu_layers=-1, threads=8,
        ))
        model.initialize()
        model.load()
        try:
            response = model.generate(GenerationRequest(
                "请用一句中文说明什么是本地推理", system_prompt="你是奇点，回答简洁。",
                max_tokens=32, temperature=0.1, seed=42,
            ))
            self.assertTrue(response.text)
            self.assertTrue(response.metadata["local_only"])
        finally:
            model.unload()


if __name__ == "__main__":
    unittest.main()
