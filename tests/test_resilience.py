from __future__ import annotations

import unittest
from pathlib import Path

from agent.core import LocalAgent
from agent.types import TaskStatus
from configs.settings import AgentConfig

from tests.helpers import AgentTestCase, make_config


class ResilienceTests(AgentTestCase):
    def test_corrupt_config_falls_back_to_safe_defaults(self) -> None:
        path = self.root / "broken.json"
        path.write_text("{not valid json", encoding="utf-8")
        loaded = AgentConfig.load(path)
        self.assertTrue(loaded.warnings)
        recovered = LocalAgent(loaded)
        try:
            self.assertEqual(recovered.run("帮助").status, TaskStatus.SUCCESS)
            self.assertEqual(recovered.config.allowed_directories, [self.root / "workspace"])
        finally:
            recovered.close()

    def test_invalid_numeric_config_is_sanitized(self) -> None:
        config = make_config(self.root, max_task_steps=-1, max_retries=999, task_timeout_seconds="bad")
        self.assertEqual(config.values["max_task_steps"], 12)
        self.assertEqual(config.values["max_retries"], 1)
        self.assertEqual(config.values["task_timeout_seconds"], 30.0)
        self.assertTrue(config.warnings)

    def test_corrupt_memory_database_does_not_crash_agent(self) -> None:
        self.agent.close()
        self.config.database_path.write_bytes(b"not a sqlite database")
        self.agent = LocalAgent(self.config)
        result = self.agent.run("记住 不应导致程序崩溃")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("数据库不可用", result.output)
        self.assertEqual(self.agent.run("计算 1+1").status, TaskStatus.SUCCESS)

    def test_corrupt_experience_database_returns_result_with_warning(self) -> None:
        self.agent.close()
        self.config.experience_database_path.write_bytes(b"broken experience database")
        self.agent = LocalAgent(self.config)
        result = self.agent.run("计算 3+3")
        self.assertEqual(result.status, TaskStatus.SUCCESS)
        self.assertIn("6", result.output)
        self.assertIn("任务历史保存失败", result.output)

    def test_corrupt_knowledge_is_reported(self) -> None:
        self.agent.close()
        self.config.knowledge_path.write_text("not-json", encoding="utf-8")
        self.agent = LocalAgent(self.config)
        result = self.agent.run("查询知识 任意")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("知识库不可用", result.output)

    def test_missing_file_is_reported(self) -> None:
        result = self.agent.run("读取文件 no_such_file.txt")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertEqual(result.steps[0].attempts[-1].code, "NOT_FOUND")
        self.assertIn("文件不存在", result.output)

    def test_empty_input_and_disabled_tool(self) -> None:
        self.assertEqual(self.agent.run("   ").status, TaskStatus.FAILED)
        self.agent.tools.unregister("calculator")
        result = self.agent.run("计算 1+1")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertIn("不存在或已禁用", result.output)


if __name__ == "__main__":
    unittest.main()
