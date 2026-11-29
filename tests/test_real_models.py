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
SERVER_MODEL = ROOT / json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))["server_model_path"]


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
                    system_prompt="你是 EvoMind，回答简洁。",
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
                "请用一句中文说明什么是本地推理", system_prompt="你是 EvoMind，回答简洁。",
                max_tokens=32, temperature=0.1, seed=42,
            ))
            self.assertTrue(response.text)
            self.assertTrue(response.metadata["local_only"])
        finally:
            model.unload()


@unittest.skipUnless(RUN_REAL and (ROOT / "checkpoints" / "Qwen3-8B-GGUF" / "Qwen3-8B-Q4_K_M.gguf").is_file(), "需要真实大上下文验证")
class RealContextWindowTests(unittest.TestCase):
    def test_context_16384_with_single_slot(self) -> None:
        model = LocalLlamaServerModel(LlamaServerSettings(
            ROOT / "checkpoints" / "llama-b12803" / "llama-server.exe",
            ROOT / "checkpoints" / "Qwen3-8B-GGUF" / "Qwen3-8B-Q4_K_M.gguf",
            context_size=16384, gpu_layers=-1, threads=8, parallel_slots=1,
        ))
        model.initialize()
        model.load()
        try:
            self.assertEqual(model.status()["context_size"], 16384)
            self.assertEqual(model.status()["parallel_slots"], 1)
            response = model.generate(GenerationRequest("请用一句中文回答什么是本地推理", max_tokens=32, temperature=0.1))
            self.assertTrue(response.text)
        finally:
            model.unload()


@unittest.skipUnless(RUN_REAL and (ROOT / "checkpoints" / "Qwen3.5-9B-GGUF" / "Qwen3.5-9B-Q4_K_M.gguf").is_file(), "需要显式验证 Qwen3.5-9B 候选权重")
class RealQwen35Tests(unittest.TestCase):
    def test_qwen35_candidate_generates_chinese_and_english_locally(self) -> None:
        model = LocalLlamaServerModel(LlamaServerSettings(
            ROOT / "checkpoints" / "llama-b12803" / "llama-server.exe",
            ROOT / "checkpoints" / "Qwen3.5-9B-GGUF" / "Qwen3.5-9B-Q4_K_M.gguf",
            context_size=16384, gpu_layers=-1, threads=8,
        ))
        model.initialize()
        model.load()
        try:
            self.assertIn("CUDA0", model.status()["device_info"])
            for prompt in ("请用一句中文说明什么是本地推理", "Explain offline inference in one English sentence."):
                response = model.generate(GenerationRequest(
                    prompt, system_prompt="你是 EvoMind，回答简洁、准确。", max_tokens=64,
                    temperature=0.1, seed=42,
                ))
                self.assertTrue(response.text.strip())
                self.assertTrue(response.metadata["local_only"])
        finally:
            model.unload()


@unittest.skipUnless(RUN_REAL and SERVER_MODEL.is_file(), "需要真实本地服务离线验证")
class RealServerOfflineTests(unittest.TestCase):
    def test_agent_generation_rejects_all_non_loopback_sockets(self) -> None:
        from agent.core import LocalAgent
        from tests.helpers import make_config
        with tempfile.TemporaryDirectory() as temporary:
            model_path = os.environ.get("LOCALAI_TEST_SERVER_MODEL", str(SERVER_MODEL))
            config = make_config(
                Path(temporary), model_type="local_llama_server",
                llama_server_executable=str(ROOT / "checkpoints" / "llama-b12803" / "llama-server.exe"),
                server_model_path=model_path,
                local_context_size=4096, local_gpu_layers=-1, local_threads=8,
                semantic_preprocessing_enabled=True, brain_fast_mode=True,
                model_planning_enabled=False, network_enabled=False, network_auto_research=False,
                autonomous_training_enabled=False,
                management_rules_path=str(ROOT / "configs" / "management_rules.json"),
            )
            real_connect = socket.socket.connect
            real_create = socket.create_connection

            def guard(address):
                host = address[0] if isinstance(address, tuple) else str(address)
                if host not in {"127.0.0.1", "localhost", "::1"}:
                    raise AssertionError(f"离线测试禁止外部连接：{host}")

            def connect(self, address, *args):
                guard(address)
                return real_connect(self, address, *args)

            def create(address, *args, **kwargs):
                guard(address)
                return real_create(address, *args, **kwargs)

            agent = LocalAgent(config)
            try:
                with patch("socket.create_connection", new=create), patch.object(socket.socket, "connect", new=connect):
                    result = agent.run("请用一句中文说明什么是本地推理")
                self.assertEqual(result.status.value, "success", result.output)
                self.assertTrue(result.output.strip())
                self.assertFalse(agent.config.values["network_enabled"])
            finally:
                agent.close()


@unittest.skipUnless(RUN_REAL and (ROOT / "checkpoints" / "evolite_router.pt").is_file(), "需要显式验证 EvoLite 自研路由权重")
class RealEvoLiteRouterTests(unittest.TestCase):
    def test_checkpoint_load_predict_and_safe_fallback(self) -> None:
        from models.base import ModelRequest
        from models.evolite import EvoLiteModel, EvoLiteSettings
        model = EvoLiteModel(EvoLiteSettings(checkpoint_path=ROOT / "checkpoints" / "evolite_router.pt"))
        model.initialize()
        model.load()
        try:
            expected = {
                "查看本机的基础系统信息": "system_info",
                "what commands can I use": "help",
                "创作一首关于时间旅行的歌词": "creative",
                "write file todo.md content train EvoLite": "unknown",
            }
            for text, intent in expected.items():
                response = model.predict(ModelRequest(text=text))
                self.assertEqual(response.intent, intent, text)
            self.assertFalse(model.status()["is_trained_language_model"])
            self.assertLess(model.status()["checkpoint_bytes"], 1_000_000)
        finally:
            model.unload()

    def test_agent_uses_real_evolite_route(self) -> None:
        from agent.core import LocalAgent
        from tests.helpers import make_config
        with tempfile.TemporaryDirectory() as temporary:
            config = make_config(
                Path(temporary), model_type="rule_based", evolite_enabled=True,
                evolite_checkpoint_path=str(ROOT / "checkpoints" / "evolite_router.pt"),
                fast_path_enabled=True, semantic_preprocessing_enabled=False,
            )
            agent = LocalAgent(config)
            try:
                result = agent.run("查看本机的基础系统信息")
                self.assertEqual(result.status.value, "success", result.output)
                self.assertEqual(result.metadata["fast_path"]["backend"], "evolite")
                self.assertEqual(result.steps[0].tool_name, "system_info")
                fallback = agent.run("新建文件 ideas.txt 并记录一个想法")
                self.assertNotIn("fast_path", fallback.metadata)
            finally:
                agent.close()


if __name__ == "__main__":
    unittest.main()
