from __future__ import annotations

import ast
import json
import re
import uuid
from pathlib import Path
from typing import Any

from agent.utils import local_timestamp
from models.generative import BaseGenerativeModel, GenerationRequest


class CodeEvolutionEngine:
    def __init__(self, storage_directory: str | Path) -> None:
        self.directory = Path(storage_directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index_path = self.directory / "index.json"

    def propose_from_model(self, model: BaseGenerativeModel, requirement: str, task_id: str) -> dict[str, Any]:
        response = model.generate(GenerationRequest(
            prompt=(
                f"改进需求：{requirement}\n"
                "为一个只读 ThoughtModule 插件提出 Python 代码。代码只是审查提案，不会被执行。"
                "不要使用文件、网络、系统命令、动态导入或反射。输出完整代码。"
            ),
            system_prompt="你是EvoMind的代码提案器。不能修改当前进程或项目文件，只生成待审查文本。",
            max_tokens=1000, temperature=0.2, seed=42,
            metadata={"task_id": task_id, "purpose": "code_proposal_only"},
        ))
        return self.propose(requirement, response.text, task_id)

    def propose(self, requirement: str, source: str, task_id: str = "manual") -> dict[str, Any]:
        if not requirement.strip() or not source.strip():
            raise ValueError("改进需求和代码提案不能为空")
        source = self._unwrap_code(source)
        try:
            ast.parse(source)
        except SyntaxError as exc:
            raise ValueError(f"代码提案语法无效：{exc}") from exc
        proposal_id = uuid.uuid4().hex[:12]
        source_path = self.directory / f"{proposal_id}.py"
        source_path.write_text(source, encoding="utf-8")
        record = {
            "id": proposal_id, "requirement": requirement.strip(), "task_id": task_id,
            "source_path": str(source_path), "status": "proposed_not_executed",
            "created_at": local_timestamp(),
            "notice": "仅保存和语法检查；未导入、未执行、未修改正式模块，未进行安全沙箱认证。",
        }
        index = self.list()
        index.append(record)
        temporary = self.index_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.index_path)
        return record

    def list(self) -> list[dict[str, Any]]:
        if not self.index_path.exists():
            return []
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("代码演化索引损坏")
        return payload

    @staticmethod
    def _unwrap_code(source: str) -> str:
        match = re.search(r"```(?:python)?\s*(.*?)```", source, re.DOTALL | re.IGNORECASE)
        return (match.group(1) if match else source).strip()
