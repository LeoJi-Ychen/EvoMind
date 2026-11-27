from __future__ import annotations

import threading
import unittest
from urllib.error import HTTPError, URLError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from agent.core import LocalAgent
from agent.types import TaskStatus
from network.client import SafeWebClient
from tools.base import ToolContext
from tools.web_tools import WebSearchTool
from network.html import WebHTMLParser

from tests.helpers import AgentTestCase


class LocalWebHandler(BaseHTTPRequestHandler):
    request_count = 0

    def do_GET(self) -> None:
        type(self).request_count += 1
        if self.path.startswith("/search"):
            body = """<html><head><title>搜索</title></head><body>
                <a class='result__a' href='/page'>本地测试资料</a></body></html>"""
        else:
            body = """<html><head><title>本地权威资料</title></head><body>
                <h1>本地测试</h1><p>本地测试是验证联网流程的方法。发布于2026-01-02。参考资料：本地规范。</p>
                <script>联网学习不应保留脚本或执行脚本</script></body></html>"""
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:
        pass


class NetworkTests(AgentTestCase):
    def test_network_is_disabled_by_default_before_any_socket(self) -> None:
        with patch("socket.getaddrinfo", side_effect=AssertionError("不应解析或连接网络")):
            result = self.agent.run("联网检索 Python 官方文档")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertEqual(result.steps[0].attempts[-1].code, "PERMISSION_DENIED")
        self.assertIn("默认关闭", result.output)

    def test_model_cannot_trigger_network_without_explicit_user_request(self) -> None:
        client = SafeWebClient(enabled=True)
        tool = WebSearchTool(client)
        with patch.object(client, "search", side_effect=AssertionError("不应联网")):
            result = tool.run({"query": "自动研究"}, ToolContext(metadata={"user_input": "随便聊聊"}))
        self.assertFalse(result.success)
        self.assertEqual(result.code, "PERMISSION_DENIED")
        self.assertIn("不得自行联网", result.error)

    def test_private_address_is_blocked(self) -> None:
        client = SafeWebClient(enabled=True, allow_http=True, allow_private_addresses=False)
        with self.assertRaises(PermissionError):
            client.fetch("http://127.0.0.1/private")

    def test_domain_allowlist_is_checked_before_dns(self) -> None:
        client = SafeWebClient(enabled=True, allowed_domains=["example.com"])
        with patch("socket.getaddrinfo", side_effect=AssertionError("不应执行 DNS")), self.assertRaises(PermissionError):
            client.fetch("https://evil.example.org/page")

    def test_connection_failure_automatically_falls_back_to_local(self) -> None:
        self.agent.web_client.enabled = True
        self.agent.knowledge.add("Python", "Python 是一种可在本地运行的编程语言。", "编程", "test")
        with patch.object(self.agent.web_client, "search", side_effect=URLError("offline")):
            result = self.agent.run("联网检索 Python 是什么？")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertTrue(result.metadata["network_fallback"]["activated"])
        self.assertIn("联网不可用", result.output)
        self.assertIn("本地知识", result.output)
        self.assertEqual(result.steps[-1].step_id, "offline_fallback")

    def test_http_error_is_not_misclassified_as_offline(self) -> None:
        self.agent.web_client.enabled = True
        error = HTTPError("https://example.com", 404, "not found", {}, None)
        with patch.object(self.agent.web_client, "search", side_effect=error):
            result = self.agent.run("联网检索 某页面")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertNotIn("network_fallback", result.metadata)
        self.assertEqual(result.steps[0].attempts[-1].code, "HTTP_ERROR")

    def test_bing_result_parser_decodes_real_source_and_skips_navigation(self) -> None:
        parser = WebHTMLParser("https://www.bing.com/search?q=python")
        parser.feed("""<a href='/search?q=python'>Skip to content</a>
            <li class='b_algo'><h2><a href='https://www.bing.com/ck/a?u=a1aHR0cHM6Ly93d3cucHl0aG9uLm9yZy8'>Python</a></h2></li>""")
        results = parser.search_results()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["url"], "https://www.python.org/")

    def test_local_http_search_fetch_and_candidate_learning(self) -> None:
        LocalWebHandler.request_count = 0
        server = ThreadingHTTPServer(("127.0.0.1", 0), LocalWebHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            self.agent.close()
            self.config.values.update(
                network_enabled=True, network_allow_http=True,
                network_allow_private_addresses=True, network_allowed_ports=[port],
                network_search_url=f"http://127.0.0.1:{port}/search",
            )
            self.agent = LocalAgent(self.config)
            ordinary = self.agent.run("你好")
            self.assertEqual(ordinary.status, TaskStatus.SUCCESS)
            self.assertEqual(LocalWebHandler.request_count, 0, "普通对话不应自动联网")

            search = self.agent.run("联网检索 本地测试")
            self.assertEqual(search.status, TaskStatus.SUCCESS, search.output)
            self.assertEqual(search.steps[0].attempts[0].data["count"], 1)
            self.assertIn("本地测试资料", search.output)

            url = f"http://127.0.0.1:{port}/page"
            fetched = self.agent.run(f"联网查阅 {url}")
            self.assertEqual(fetched.status, TaskStatus.SUCCESS, fetched.output)
            self.assertIn("本地测试是验证联网流程的方法", fetched.output)
            self.assertNotIn("联网学习不应保留脚本", fetched.output)

            learned = self.agent.run(f"联网学习 {url} 本地测试")
            self.assertEqual(learned.status, TaskStatus.SUCCESS, learned.output)
            data = learned.steps[0].attempts[0].data
            self.assertEqual(data["candidate"]["status"], "candidate")
            self.assertIn("联网流程", data["candidate"]["statement"])
            self.assertNotIn("script", data["candidate"]["statement"])
            self.assertIn("复检", learned.output)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
