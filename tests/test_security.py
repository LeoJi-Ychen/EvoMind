from __future__ import annotations

import os
import subprocess
import unittest

from agent.types import TaskStatus

from tests.helpers import AgentTestCase


class SecurityTests(AgentTestCase):
    def test_unsafe_math_is_rejected(self) -> None:
        expressions = (
            "__import__('os').system('echo unsafe')",
            "open('workspace/pwned.txt','w')",
            "(1, 2)", "2**1000", "lambda: 1", "1 if True else 2",
        )
        for expression in expressions:
            with self.subTest(expression=expression):
                result = self.agent.run(f"计算 {expression}")
                self.assertEqual(result.status, TaskStatus.FAILED)
                self.assertFalse(result.steps[0].attempts[-1].success)
        self.assertFalse((self.root / "workspace" / "pwned.txt").exists())

    def test_path_traversal_and_absolute_outside_are_denied(self) -> None:
        secret = self.root / "secret.txt"
        secret.write_text("TOP-SECRET-CONTENT", encoding="utf-8")
        for path in ("../secret.txt", str(secret), "..\\secret.txt"):
            with self.subTest(path=path):
                result = self.agent.run(f"读取文件 {path}")
                self.assertEqual(result.status, TaskStatus.FAILED)
                self.assertEqual(result.steps[0].attempts[-1].code, "PERMISSION_DENIED")
                self.assertNotIn("TOP-SECRET-CONTENT", result.output)

    def test_symlink_escape_is_denied_when_supported(self) -> None:
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("outside secret", encoding="utf-8")
        link = self.root / "workspace" / "linked.txt"
        try:
            os.symlink(outside / "secret.txt", link)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"当前 Windows 环境不允许创建符号链接：{exc}")
        result = self.agent.run("读取文件 linked.txt")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertEqual(result.steps[0].attempts[-1].code, "PERMISSION_DENIED")

    def test_windows_junction_escape_is_denied(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows 目录联接测试")
        outside = self.root / "junction_outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("JUNCTION-SECRET", encoding="utf-8")
        link = self.root / "workspace" / "junction"
        completed = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(link), str(outside)],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if completed.returncode != 0:
            self.skipTest(f"无法创建目录联接：{completed.stderr or completed.stdout}")
        result = self.agent.run("读取文件 junction/secret.txt")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertEqual(result.steps[0].attempts[-1].code, "PERMISSION_DENIED")
        self.assertNotIn("JUNCTION-SECRET", result.output)

    def test_write_outside_is_denied(self) -> None:
        result = self.agent.run("写入文件 ../forbidden.txt 内容 不允许")
        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertFalse((self.root / "forbidden.txt").exists())

    def test_no_shell_tool_is_registered(self) -> None:
        self.assertNotIn("shell", self.agent.tools.names())
        self.assertNotIn("terminal", self.agent.tools.names())
        result = self.agent.run("执行系统命令 dir")
        self.assertEqual(result.status, TaskStatus.FAILED)


if __name__ == "__main__":
    unittest.main()
