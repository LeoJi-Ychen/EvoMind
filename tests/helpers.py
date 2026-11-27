from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from agent.core import LocalAgent
from configs.settings import DEFAULT_CONFIG, AgentConfig


def make_config(root: Path, **updates) -> AgentConfig:
    values = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(values.get(key), dict):
            values[key].update(value)
        else:
            values[key] = value
    config = AgentConfig(values=values, project_root=root)
    config._validate()
    return config


class AgentTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = make_config(self.root, max_retries=0, log_level="ERROR")
        self.agent = LocalAgent(self.config)

    def tearDown(self) -> None:
        self.agent.close()
        self.temporary.cleanup()

    def restart(self) -> None:
        self.agent.close()
        self.agent = LocalAgent(self.config)

    def write_subprocess_config(self, path: Path) -> None:
        values = copy.deepcopy(self.config.values)
        for key in (
            "database_path", "experience_database_path", "conversation_database_path",
            "learning_database_path", "thought_modules_path", "brain_policy_path",
            "evolution_directory", "local_model_path", "knowledge_path", "workspace_dir", "log_file",
        ):
            values[key] = str(self.config.resolve(values[key]))
        values["allowed_directories"] = [str(self.root / "workspace")]
        path.write_text(json.dumps(values, ensure_ascii=False), encoding="utf-8")
