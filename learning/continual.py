from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

from agent.types import ToolResult
from agent.utils import local_timestamp
from knowledge.store import KnowledgeStore
from learning.experience import ExperienceStore
from network.authority import AuthorityEvaluator
from tools.base import ToolContext
from tools.calculator import CalculatorTool


class ContinualLearner:
    def __init__(
        self,
        database_path: str | Path,
        knowledge: KnowledgeStore,
        experience: ExperienceStore,
        auto_promote: bool = False,
        review_after_days: int = 30,
    ) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.knowledge = knowledge
        self.experience = experience
        self.auto_promote = auto_promote
        self.review_after_days = review_after_days
        self.authority = AuthorityEvaluator()
        self._lock = threading.RLock()
        self._initialization_error: Exception | None = None
        try:
            self._initialize()
        except (OSError, sqlite3.Error) as exc:
            self._initialization_error = exc

    def _initialize(self) -> None:
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS learning_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, statement TEXT NOT NULL,
                    normalized TEXT NOT NULL UNIQUE, status TEXT NOT NULL,
                    authority_score REAL NOT NULL, verification_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_verified TEXT,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS learning_evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id INTEGER NOT NULL,
                    source_type TEXT NOT NULL, source_ref TEXT NOT NULL, url TEXT,
                    domain TEXT, authority_score REAL NOT NULL, created_at TEXT NOT NULL,
                    FOREIGN KEY(candidate_id) REFERENCES learning_candidates(id)
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS reflections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, report_json TEXT NOT NULL, created_at TEXT NOT NULL
                )"""
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._initialization_error is not None:
            raise RuntimeError(f"持续学习数据库不可用：{self._initialization_error}")
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def normalize(statement: str) -> str:
        return re.sub(r"[\s。！？!?；;]+$", "", statement.strip().casefold())

    def propose(
        self,
        statement: str,
        source_type: str = "user",
        source_ref: str = "manual",
        url: str | None = None,
        has_citations: bool = False,
        has_publication_date: bool = False,
    ) -> dict[str, Any]:
        statement = statement.strip()
        normalized = self.normalize(statement)
        if not 4 <= len(statement) <= 5000 or not normalized:
            raise ValueError("学习内容长度应为 4 到 5000 字符")
        authority = self.authority.evaluate(url, source_type, has_citations, has_publication_date)
        domain = (urlsplit(url).hostname or "").casefold() if url else None
        now = local_timestamp()
        with self._lock, self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM learning_candidates WHERE normalized = ?", (normalized,)
            ).fetchone()
            if row is None:
                cursor = connection.execute(
                    """INSERT INTO learning_candidates(
                        statement,normalized,status,authority_score,created_at,updated_at,metadata
                    ) VALUES (?,?,?,?,?,?,?)""",
                    (statement, normalized, "candidate", authority["score"], now, now, json.dumps({"authority_reasons": authority["reasons"]}, ensure_ascii=False)),
                )
                candidate_id = int(cursor.lastrowid)
            else:
                candidate_id = int(row["id"])
                metadata = json.loads(row["metadata"])
                metadata["authority_reasons"] = list(dict.fromkeys([
                    *metadata.get("authority_reasons", []), *authority["reasons"],
                ]))
                connection.execute(
                    "UPDATE learning_candidates SET authority_score = MAX(authority_score,?),updated_at=?,metadata=? WHERE id=?",
                    (authority["score"], now, json.dumps(metadata, ensure_ascii=False), candidate_id),
                )
            duplicate = connection.execute(
                "SELECT 1 FROM learning_evidence WHERE candidate_id=? AND source_type=? AND source_ref=? AND IFNULL(url,'')=IFNULL(?, '')",
                (candidate_id, source_type, source_ref, url),
            ).fetchone()
            if not duplicate:
                connection.execute(
                    """INSERT INTO learning_evidence(
                        candidate_id,source_type,source_ref,url,domain,authority_score,created_at
                    ) VALUES (?,?,?,?,?,?,?)""",
                    (candidate_id, source_type, source_ref, url, domain, authority["score"], now),
                )
        verification = self.verify_all()
        reflection = self.reflect()
        candidate = self.get(candidate_id)
        if self.auto_promote and self._promotion_ready(candidate) and candidate["status"] == "candidate":
            candidate = self.accept(candidate_id, automatic=True)
        return {"candidate": candidate, "verification": verification, "reflection": reflection}

    def observe(self, statement: str, task_id: str) -> dict[str, Any] | None:
        stripped = statement.strip()
        if (
            not 4 <= len(stripped) <= 500
            or stripped.endswith(("?", "？"))
            or re.match(r"^(计算|查询|读取|写入|搜索|删除|清空|导出|导入|记住|帮助|calculate|read|write|search|delete|clear|import|export|remember)", stripped, re.IGNORECASE)
            or not re.search(r"是|为|=|\b(?:is|are)\b", stripped, re.IGNORECASE)
        ):
            return None
        return self.propose(stripped, source_type="conversation", source_ref=task_id)

    def get(self, candidate_id: int) -> dict[str, Any]:
        with self._lock, self._connection() as connection:
            row = connection.execute("SELECT * FROM learning_candidates WHERE id=?", (candidate_id,)).fetchone()
            if row is None:
                raise KeyError(f"学习候选不存在：{candidate_id}")
            evidence = connection.execute(
                "SELECT * FROM learning_evidence WHERE candidate_id=? ORDER BY id", (candidate_id,)
            ).fetchall()
        result = dict(row)
        result["metadata"] = json.loads(result["metadata"])
        result["evidence"] = [dict(item) for item in evidence]
        result["independent_sources"] = len({item["domain"] or item["source_ref"] for item in evidence})
        return result

    def list_candidates(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        where = " WHERE status=?" if status else ""
        parameters: list[Any] = [status] if status else []
        parameters.append(max(1, min(limit, 500)))
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                f"SELECT id FROM learning_candidates{where} ORDER BY updated_at DESC,id DESC LIMIT ?", parameters
            ).fetchall()
        return [self.get(int(row["id"])) for row in rows]

    def accept(self, candidate_id: int, automatic: bool = False) -> dict[str, Any]:
        candidate = self.get(candidate_id)
        if candidate["status"] == "needs_review":
            raise ValueError("候选存在冲突或已过期，必须先人工复核证据")
        if automatic and not self._promotion_ready(candidate):
            raise ValueError("候选未达到自动晋级策略")
        with self._lock, self._connection() as connection:
            connection.execute(
                "UPDATE learning_candidates SET status='verified',updated_at=?,last_verified=? WHERE id=?",
                (local_timestamp(), local_timestamp(), candidate_id),
            )
        source = f"learning://candidate/{candidate_id}"
        existing = next((item for item in self.knowledge.list_all() if item.get("source") == source), None)
        tags = "持续学习,已复核" if not automatic else "持续学习,多源策略晋级"
        if existing:
            self.knowledge.update(existing["id"], existing["title"], candidate["statement"], tags)
        else:
            self.knowledge.add(
                f"学习候选 {candidate_id}", candidate["statement"],
                tags=tags, source=source,
            )
        self.experience.add_verified_learning_sample(candidate_id, candidate["statement"], automatic)
        return self.get(candidate_id)

    def reject(self, candidate_id: int, reason: str) -> dict[str, Any]:
        candidate = self.get(candidate_id)
        metadata = candidate["metadata"]
        metadata["rejection_reason"] = reason.strip()
        with self._lock, self._connection() as connection:
            connection.execute(
                "UPDATE learning_candidates SET status='rejected',updated_at=?,metadata=? WHERE id=?",
                (local_timestamp(), json.dumps(metadata, ensure_ascii=False), candidate_id),
            )
        return self.get(candidate_id)

    def verify_all(self) -> dict[str, Any]:
        candidates = self.list_candidates(limit=500)
        conflicts: set[int] = set()
        conflict_map: dict[int, list[int]] = {}
        for index, candidate in enumerate(candidates):
            for other in candidates[index + 1 :]:
                if self._contradicts(candidate["statement"], other["statement"]):
                    conflicts.update((candidate["id"], other["id"]))
                    conflict_map.setdefault(candidate["id"], []).append(other["id"])
                    conflict_map.setdefault(other["id"], []).append(candidate["id"])
        now = local_timestamp()
        for candidate in candidates:
            metadata = candidate["metadata"]
            if candidate["id"] in conflicts:
                metadata["conflicts"] = conflict_map[candidate["id"]]
                status = "needs_review"
            else:
                metadata.pop("conflicts", None)
                status = "candidate" if candidate["status"] == "needs_review" else candidate["status"]
                if status == "verified" and candidate.get("last_verified"):
                    age = datetime.now().astimezone() - datetime.fromisoformat(candidate["last_verified"])
                    if age.days >= self.review_after_days:
                        status = "needs_review"
                        metadata["stale"] = True
            with self._lock, self._connection() as connection:
                connection.execute(
                    """UPDATE learning_candidates SET status=?,verification_count=verification_count+1,
                    last_verified=?,metadata=? WHERE id=?""",
                    (status, now, json.dumps(metadata, ensure_ascii=False), candidate["id"]),
                )
            self._sync_knowledge_review(candidate["id"], candidate["id"] in conflicts)
        experience_errors = self._verify_past_calculations()
        return {"checked_candidates": len(candidates), "conflicts": sorted(conflicts), "calculation_errors": experience_errors}

    @staticmethod
    def _fact_parts(statement: str) -> tuple[str, str] | None:
        match = re.match(r"^\s*(.{1,80}?)\s*(?:是|为|=|\bis\b|\bare\b)\s*(.{1,500})$", statement, re.IGNORECASE)
        if not match:
            return None
        return ContinualLearner.normalize(match.group(1)), ContinualLearner.normalize(match.group(2))

    @staticmethod
    def _contradicts(left: str, right: str) -> bool:
        left_parts, right_parts = ContinualLearner._fact_parts(left), ContinualLearner._fact_parts(right)
        if not left_parts or not right_parts or left_parts[0] != right_parts[0]:
            return False
        return left_parts[1] != right_parts[1]

    def _sync_knowledge_review(self, candidate_id: int, needs_review: bool) -> None:
        source = f"learning://candidate/{candidate_id}"
        for item in self.knowledge.list_all():
            if item.get("source") != source:
                continue
            tags = [tag for tag in item.get("tags", "").split(",") if tag and tag != "待复核"]
            if needs_review:
                tags.append("待复核")
            self.knowledge.update(item["id"], item["title"], item["content"], ",".join(tags))

    def _verify_past_calculations(self) -> list[dict[str, Any]]:
        errors: list[dict[str, Any]] = []
        calculator = CalculatorTool()
        for history in self.experience.history(limit=100):
            try:
                task = self.experience.get_task(history["task_id"])
            except Exception:
                continue
            for step in task.get("steps", []):
                if step.get("tool_name") != "calculator":
                    continue
                for attempt in step.get("attempts", []):
                    data = attempt.get("data") or {}
                    if not attempt.get("success") or "expression" not in data:
                        continue
                    current = calculator.run({"expression": data["expression"]}, ToolContext())
                    if not current.success or current.data.get("value") != data.get("value"):
                        errors.append({"task_id": task["task_id"], "old": data.get("value"), "new": current.data})
        return errors

    def reflect(self) -> dict[str, Any]:
        candidates = self.list_candidates(limit=500)
        status_counts: dict[str, int] = {}
        for candidate in candidates:
            status = candidate["status"]
            status_counts[status] = status_counts.get(status, 0) + 1
        history = self.experience.history(limit=200)
        task_counts: dict[str, int] = {}
        for task in history:
            task_counts[task["status"]] = task_counts.get(task["status"], 0) + 1
        report = {
            "created_at": local_timestamp(), "candidate_status": status_counts,
            "task_status": task_counts,
            "statement": "已复检候选冲突与历史计算；未联网的事实不能被宣称已验证为真。",
        }
        with self._lock, self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO reflections(report_json,created_at) VALUES (?,?)",
                (json.dumps(report, ensure_ascii=False), report["created_at"]),
            )
        report["id"] = int(cursor.lastrowid)
        return report

    @staticmethod
    def _promotion_ready(candidate: dict[str, Any]) -> bool:
        return candidate["independent_sources"] >= 2 and candidate["authority_score"] >= 0.65
