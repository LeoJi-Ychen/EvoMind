from __future__ import annotations

import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from unittest.mock import patch

import numpy as np
from PIL import Image

from agent.core import LocalAgent
from agent.types import TaskStatus
from models.generative import GenerationResponse
from multimodal.audio import MeloTTSSynthesizer
from multimodal.encoder import MediaEncoder
from multimodal.hub import SpecialistModelHub
from multimodal.long_text import LongTextProcessor
from tests.helpers import AgentTestCase
from tests.test_v02_network import LocalWebHandler
from tests.test_v07_model_dominant import DominantFakeModel


class ResearchFakeModel(DominantFakeModel):
    def generate(self, request):
        purpose = request.metadata.get("purpose")
        if purpose == "auto_research_decision":
            return GenerationResponse(json.dumps({
                "need_research": True, "query": "本地测试技术", "reason": "缺少资料", "confidence": 0.95,
            }, ensure_ascii=False), self.architecture)
        if purpose == "semantic_preprocessing":
            return GenerationResponse(json.dumps({
                "standalone_input": "请介绍本地测试技术", "primary_intent": "knowledge",
                "confidence": 0.95, "arguments": {},
            }, ensure_ascii=False), self.architecture)
        if purpose == "model_first_planning":
            return GenerationResponse(json.dumps({"mode": "cognitive", "confidence": 0.9}), self.architecture)
        return super().generate(request)


class IrrelevantWebHandler(LocalWebHandler):
    def do_GET(self) -> None:
        if self.path.startswith("/search"):
            body = "<html><body><a class='result__a' href='/irrelevant'>Wheel of Names</a></body></html>"
        else:
            body = "<html><head><title>Wheel of Names</title></head><body>Definition of savings challenges and a random name wheel.</body></html>"
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class AutoResearchTests(AgentTestCase):
    def prepare(self, handler=LocalWebHandler) -> tuple[ThreadingHTTPServer, int]:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.agent.close()
        self.config.values.update(
            network_enabled=True, network_auto_research=True, network_auto_learn=True,
            network_allow_http=True, network_allow_private_addresses=True,
            network_allowed_ports=[port], network_search_url=f"http://127.0.0.1:{port}/search",
            semantic_preprocessing_enabled=True, model_planning_enabled=True,
            model_evaluation_enabled=True,
        )
        self.agent = LocalAgent(self.config)
        self.agent.models.register("research_fake", ResearchFakeModel)
        self.agent.switch_model("research_fake")
        self._server_thread = thread
        return server, port

    def tearDown(self) -> None:
        super().tearDown()
        if hasattr(self, "_server_thread"):
            self._server_thread.join(timeout=0.1)

    def test_missing_information_triggers_research_and_candidate_learning(self) -> None:
        server, _ = self.prepare()
        try:
            result = self.agent.run("请介绍本地测试技术")
            research = result.metadata["auto_research"]
            self.assertTrue(research["needed"])
            self.assertEqual(len(research["sources"]), 1)
            self.assertEqual(len(research["candidate_ids"]), 1)
            self.assertEqual([step.tool_name for step in result.steps[:2]], ["web_search", "web_fetch"])
            self.assertEqual(self.agent.learner.list_candidates()[0]["status"], "candidate")
        finally:
            server.shutdown()
            server.server_close()

    def test_unverified_history_does_not_block_new_research(self) -> None:
        server, _ = self.prepare()
        try:
            self.agent.conversation.record("user", "请介绍本地测试技术")
            self.agent.conversation.record("assistant", "错误的旧答案：无需查询")
            result = self.agent.run("请介绍本地测试技术")
            self.assertTrue(result.metadata["auto_research"]["needed"])
            self.assertTrue(result.metadata["auto_research"]["sources"])
        finally:
            server.shutdown()
            server.server_close()

    def test_named_local_product_knowledge_avoids_unnecessary_research(self) -> None:
        server, _ = self.prepare()
        try:
            self.agent.knowledge.add("EvoMind V4.0", "EvoMind 使用本地模型完成推理。", "agent,本地")
            result = self.agent.run("请介绍 EvoMind 的本地推理能力")
            self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
            self.assertFalse(result.metadata["auto_research"]["needed"])
            self.assertNotIn("Wheel of Names", result.output)
            self.agent.knowledge.add("本地推理", "本地推理是在用户设备上运行模型。", "本地,模型")
            local = self.agent.run("请用一句中文说明什么是本地推理")
            self.assertFalse(local.metadata["auto_research"]["needed"])
        finally:
            server.shutdown()
            server.server_close()

    def test_irrelevant_web_page_is_not_used_as_evidence_or_learning(self) -> None:
        server, _ = self.prepare(IrrelevantWebHandler)
        try:
            result = self.agent.run("请介绍本地测试技术")
            research = result.metadata["auto_research"]
            self.assertEqual(research["sources"], [])
            self.assertEqual(research["candidate_ids"], [])
            self.assertTrue(research["rejected_sources"])
            self.assertNotIn("Wheel of Names", result.output)
            self.assertTrue(any(step.tool_name == "web_fetch" for step in result.steps))
        finally:
            server.shutdown()
            server.server_close()

    def test_generic_english_words_do_not_make_irrelevant_page_relevant(self) -> None:
        class EnglishResearchFakeModel(ResearchFakeModel):
            def generate(self, request):
                if request.metadata.get("purpose") == "auto_research_decision":
                    return GenerationResponse(json.dumps({
                        "need_research": True, "query": "local inference definition",
                        "reason": "缺少资料", "confidence": 0.95,
                    }), self.architecture)
                return super().generate(request)

        server, _ = self.prepare(IrrelevantWebHandler)
        try:
            self.agent.models.register("english_research", EnglishResearchFakeModel)
            self.agent.switch_model("english_research")
            result = self.agent.run("请用一句中文说明什么是本地推理")
            self.assertEqual(result.metadata["auto_research"]["sources"], [])
            self.assertNotIn("Wheel of Names", result.output)
        finally:
            server.shutdown()
            server.server_close()

    def test_python_version_uses_release_notes_not_index(self) -> None:
        from research.coordinator import AutoResearchCoordinator
        self.assertEqual(
            AutoResearchCoordinator._official_urls("Python 3.13 有什么新特性"),
            ["https://docs.python.org/3.13/whatsnew/3.13.html"],
        )

    def test_research_failure_keeps_local_agent_available(self) -> None:
        server, _ = self.prepare()
        try:
            with patch.object(self.agent.web_client, "search", side_effect=URLError("offline")):
                result = self.agent.run("请介绍本地测试技术")
            self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
            self.assertTrue(result.metadata["auto_research"]["warnings"])
            self.assertIn("联网不可用", result.output)
        finally:
            server.shutdown()
            server.server_close()


class MediaInfrastructureTests(AgentTestCase):
    def test_real_mp3_and_mp4_encoding(self) -> None:
        rate = 16000
        samples = (0.15 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)).astype(np.float32)
        mp3 = self.root / "workspace" / "tone.mp3"
        audio = MediaEncoder.write_mp3(samples, rate, mp3)
        self.assertTrue(any(stream["type"] == "audio" for stream in audio["streams"]))
        images = [Image.new("RGB", (640, 480), color) for color in ("red", "blue")]
        mp4 = self.root / "workspace" / "test.mp4"
        video = MediaEncoder.write_mp4(images, mp4, mp3, seconds_per_image=0.5, fps=10)
        self.assertIn("mp4", video["format"])
        self.assertGreater(video["duration_seconds"], 0.4)
        self.assertTrue(any(stream["codec"] == "h264" for stream in video["streams"]))
        self.assertTrue(any(stream["codec"] == "aac" for stream in video["streams"]))

    def test_long_text_chunking_and_reduce(self) -> None:
        model = DominantFakeModel()
        model.initialize()
        model.load()
        processor = LongTextProcessor(model, chunk_chars=20)
        result = processor.summarize("第一段内容AAAAAAAAAA\n\n第二段内容BBBBBBBBBB\n\n第三段内容CCCCCCCCCC")
        self.assertGreaterEqual(result["chunks"], 2)
        self.assertEqual(result["method"], "map_reduce_with_chunk_citations")

    def test_long_tts_text_is_chunked(self) -> None:
        chunks = MeloTTSSynthesizer._chunks("短句。" * 200)
        self.assertTrue(all(len(chunk) <= 180 for chunk in chunks))
        self.assertGreater(len(chunks), 1)

    def test_specialist_hub_unloads_and_restores_main_model(self) -> None:
        events = []
        hub = SpecialistModelHub(
            lambda: events.append("unload_main") or True,
            lambda: events.append("reload_main"),
        )
        class Specialist:
            def unload(self):
                events.append("unload_specialist")
        result = hub.run("test", lambda: Specialist(), lambda model: "done")
        self.assertEqual(result, "done")
        self.assertEqual(events, ["unload_main", "unload_specialist", "reload_main"])


if __name__ == "__main__":
    unittest.main()
