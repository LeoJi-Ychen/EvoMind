from __future__ import annotations

import json
import socket
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.core import LocalAgent
from agent.types import TaskStatus
from models.base import BaseModel, ModelRequest, ModelResponse
from tools.base import BaseTool, ToolContext
from agent.types import ToolResult

from tests.helpers import AgentTestCase


class FixedModel(BaseModel):
    architecture = "test_fixed"

    def predict(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse("calculate", 1.0, {"expression": "6*7"}, source_text=request.text, reasoning="测试模型")


class ConstantCalculator(BaseTool):
    name = "calculator"

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        return ToolResult.ok({"value": 42, "formatted": "替换工具结果：42"})


class EchoModel(BaseModel):
    architecture = "test_echo_router"

    def predict(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse("tool:echo", 1.0, {"text": request.text}, source_text=request.text)


class EchoTool(BaseTool):
    name = "echo"

    def execute(self, arguments: dict, context: ToolContext) -> ToolResult:
        return ToolResult.ok({"formatted": f"扩展工具：{self.required_string(arguments, 'text')}"})


class AgentCoreTests(AgentTestCase):
    def test_start_status_and_single_command(self) -> None:
        status = self.agent.status()
        self.assertEqual(status["model"]["architecture"], "rule_based")
        self.assertFalse(status["model"]["is_trained_language_model"])
        result = self.agent.run("帮助")
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertIn("可用本地指令", result.output)

    def test_basic_and_english_calculation(self) -> None:
        cases = {"计算 2*(3+4)": 14, "calculate sqrt(16)+2": 6, "10//3": 3, "计算 -2^2": -4}
        for command, expected in cases.items():
            with self.subTest(command=command):
                result = self.agent.run(command)
                self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
                self.assertEqual(result.steps[-1].attempts[-1].data["value"], expected)

    def test_memory_save_query_and_restart(self) -> None:
        added = self.agent.run("记住 我喜欢完全离线的AI")
        self.assertEqual(added.status, TaskStatus.SUCCESS, added.output)
        found = self.agent.run("查询记忆 离线")
        self.assertIn("完全离线的AI", found.output)
        self.restart()
        found_after_restart = self.agent.run("recall 离线")
        self.assertIn("完全离线的AI", found_after_restart.output)
        self.assertGreaterEqual(found_after_restart.steps[0].attempts[0].data["count"], 1)

    def test_memory_update_delete_category_time_and_export_import(self) -> None:
        item = self.agent.long_term.add("项目代号 Orion", "project")
        changed = self.agent.long_term.update(item["id"], "项目代号 Polaris")
        self.assertEqual(changed["content"], "项目代号 Polaris")
        self.assertEqual(len(self.agent.long_term.search(category="project")), 1)
        self.assertEqual(len(self.agent.long_term.search(start_time="2000-01-01", end_time="2999-01-01")), 1)
        self.agent.confirmation_handler = lambda message: True
        exported = self.agent.run("导出记忆 backup.json")
        self.assertEqual(exported.status, TaskStatus.SUCCESS, exported.output)
        self.agent.long_term.clear()
        imported = self.agent.run("导入记忆 backup.json")
        self.assertEqual(imported.status, TaskStatus.SUCCESS, imported.output)
        self.assertIn("Polaris", self.agent.run("查询记忆 Polaris").output)
        deleted = self.agent.run(f"删除记忆 {self.agent.long_term.search()[0]['id']}")
        self.assertEqual(deleted.status, TaskStatus.SUCCESS, deleted.output)

    def test_file_read_write_and_search(self) -> None:
        (self.root / "workspace" / "notes.txt").write_text("离线文件内容", encoding="utf-8")
        read = self.agent.run("读取文件 notes.txt")
        self.assertEqual(read.status, TaskStatus.SUCCESS)
        self.assertIn("离线文件内容", read.output)
        written = self.agent.run("写入文件 new.txt 内容 你好，LocalAI")
        self.assertEqual(written.status, TaskStatus.SUCCESS, written.output)
        self.assertEqual((self.root / "workspace" / "new.txt").read_text(encoding="utf-8"), "你好，LocalAI")
        found = self.agent.run("搜索文件 *.txt")
        self.assertIn("notes.txt", found.output)
        self.assertIn("new.txt", found.output)

    def test_file_overwrite_requires_confirmation(self) -> None:
        target = self.root / "workspace" / "safe.txt"
        self.assertEqual(self.agent.run("写入文件 safe.txt 内容 原始内容").status, TaskStatus.SUCCESS)
        self.agent.confirmation_handler = lambda message: False
        denied = self.agent.run("覆盖写入文件 safe.txt 内容 不应写入")
        self.assertEqual(denied.status, TaskStatus.CANCELLED)
        self.assertEqual(target.read_text(encoding="utf-8"), "原始内容")
        self.agent.confirmation_handler = lambda message: True
        allowed = self.agent.run("覆盖写入文件 safe.txt 内容 已确认")
        self.assertEqual(allowed.status, TaskStatus.SUCCESS, allowed.output)
        self.assertEqual(target.read_text(encoding="utf-8"), "已确认")

    def test_knowledge_search_crud_and_formats(self) -> None:
        added = self.agent.run("添加知识 本地推理 | 所有计算均在本机完成 | agent,离线")
        self.assertEqual(added.status, TaskStatus.SUCCESS, added.output)
        found = self.agent.run("查询知识 本地推理")
        self.assertIn("所有计算均在本机完成", found.output)
        self.assertIn("来源：manual", found.output)
        self.assertIn("未找到", self.agent.run("查询知识 不存在的关键词").output)
        item_id = added.steps[0].attempts[0].data["item"]["id"]
        updated = self.agent.run(f"修改知识 {item_id} | 本地推理 | 更新后的内容 | 本地")
        self.assertEqual(updated.status, TaskStatus.SUCCESS, updated.output)
        self.agent.confirmation_handler = lambda message: True
        self.assertEqual(self.agent.run(f"删除知识 {item_id}").status, TaskStatus.SUCCESS)
        for suffix, content in (
            ("txt", "文本知识内容"), ("md", "# Markdown 知识"),
            ("json", json.dumps([{"title": "JSON", "content": "JSON 知识内容"}], ensure_ascii=False)),
            ("jsonl", json.dumps({"title": "JSONL", "content": "JSONL 知识内容"}, ensure_ascii=False) + "\n"),
        ):
            with self.subTest(suffix=suffix):
                (self.root / "workspace" / f"knowledge.{suffix}").write_text(content, encoding="utf-8")
                imported = self.agent.run(f"导入知识 knowledge.{suffix}")
                self.assertEqual(imported.status, TaskStatus.SUCCESS, imported.output)
                self.assertIn("1", imported.steps[0].attempts[0].data["formatted"])

    def test_multistep_task_uses_previous_result(self) -> None:
        result = self.agent.run("计算 2+3，然后记住结果")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(result.steps[0].attempts[0].data["value"], 5)
        self.assertIn("计算结果：5", result.steps[1].attempts[0].data["item"]["content"])

    def test_unknown_instruction_is_explicit(self) -> None:
        result = self.agent.run("请预测明天股票市场并写一首诗")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("暂不支持或无法理解", result.output)
        self.assertEqual(result.steps[0].attempts, [])

    def test_task_history_feedback_correction_and_jsonl(self) -> None:
        result = self.agent.run("计算 8*8")
        history = self.agent.experience.history()
        self.assertTrue(any(item["task_id"] == result.task_id for item in history))
        feedback = self.agent.feedback(result.task_id, 2, "需要更正")
        correction = self.agent.correct(result.task_id, "64（用户纠正样本）")
        self.assertNotEqual(feedback["sample_id"], correction["sample_id"])
        self.agent.confirmation_handler = lambda message: True
        count, path = self.agent.export_samples("samples.jsonl")
        self.assertEqual(count, 2)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[-1]["expected_output"], "64（用户纠正样本）")
        self.assertEqual(rows[-1]["input_text"], "计算 8*8")

    def test_core_functions_with_network_calls_blocked(self) -> None:
        self.agent.knowledge.add("离线", "无需网络即可检索")
        with patch("socket.create_connection", side_effect=AssertionError("禁止联网")), patch.object(
            socket.socket, "connect", side_effect=AssertionError("禁止联网")
        ):
            self.assertEqual(self.agent.run("计算 1+2").status, TaskStatus.SUCCESS)
            self.assertEqual(self.agent.run("记住 离线测试").status, TaskStatus.SUCCESS)
            self.assertIn("离线测试", self.agent.run("查询记忆 离线测试").output)
            self.assertIn("无需网络", self.agent.run("查询知识 离线").output)
            self.assertEqual(self.agent.run("系统信息").status, TaskStatus.SUCCESS)

    def test_model_and_tool_are_replaceable(self) -> None:
        self.agent.models.register("fixed", FixedModel)
        self.agent.switch_model("fixed")
        self.assertEqual(self.agent.model.architecture, "test_fixed")
        self.agent.tools.register(ConstantCalculator(), replace=True)
        result = self.agent.run("任意文本")
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertIn("42", result.output)

    def test_new_tool_uses_generic_route_without_core_changes(self) -> None:
        self.agent.models.register("echo", EchoModel)
        self.agent.tools.register(EchoTool())
        self.agent.switch_model("echo")
        result = self.agent.run("新工具输入")
        self.assertEqual(result.status, TaskStatus.SUCCESS, result.output)
        self.assertEqual(result.output, "扩展工具：新工具输入")

    def test_cli_start_exit_and_once(self) -> None:
        project = Path(__file__).resolve().parents[1]
        config_path = self.root / "cli_config.json"
        self.write_subprocess_config(config_path)
        startup = subprocess.run(
            [sys.executable, str(project / "main.py"), "--config", str(config_path)],
            input="/quit\n", text=True, encoding="utf-8", capture_output=True,
            cwd=project, timeout=20, check=False,
        )
        self.assertEqual(startup.returncode, 0, startup.stderr)
        self.assertIn("已启动", startup.stdout)
        once = subprocess.run(
            [sys.executable, str(project / "main.py"), "--config", str(config_path), "--once", "计算 20+22"],
            text=True, encoding="utf-8", capture_output=True, cwd=project, timeout=20, check=False,
        )
        self.assertEqual(once.returncode, 0, once.stderr)
        self.assertIn("42", once.stdout)
        self.assertIn("success", once.stdout)


if __name__ == "__main__":
    unittest.main()
