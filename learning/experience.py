from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator

from agent.types import TaskResult
from agent.utils import local_timestamp


class ExperienceStore:
    def __init__(self, database_path: str | Path) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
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
                """CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY, user_input TEXT NOT NULL, status TEXT NOT NULL,
                    output TEXT NOT NULL, task_json TEXT NOT NULL, created_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,
                    rating INTEGER, comment TEXT NOT NULL DEFAULT '', correction TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(task_id) REFERENCES tasks(task_id)
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS training_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,
                    input_text TEXT NOT NULL, predicted_output TEXT NOT NULL,
                    expected_output TEXT, rating INTEGER, feedback TEXT NOT NULL DEFAULT '',
                    sample_type TEXT NOT NULL, created_at TEXT NOT NULL
                )"""
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_tasks_created ON tasks(created_at)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_feedback_task ON feedback(task_id)")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._initialization_error is not None:
            raise RuntimeError(f"经验数据库不可用：{self._initialization_error}")
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def record_task(self, result: TaskResult) -> None:
        with self._lock, self._connection() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO tasks(task_id,user_input,status,output,task_json,created_at) VALUES (?,?,?,?,?,?)",
                (
                    result.task_id, result.user_input, result.status.value, result.output,
                    json.dumps(result.to_dict(), ensure_ascii=False), result.finished_at or local_timestamp(),
                ),
            )

    def get_task(self, task_id: str) -> dict[str, Any]:
        with self._lock, self._connection() as connection:
            row = connection.execute("SELECT task_json FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            raise KeyError(f"任务不存在：{task_id}")
        return json.loads(row["task_json"])

    def history(self, limit: int = 10, status: str | None = None) -> list[dict[str, Any]]:
        parameters: list[Any] = []
        where = ""
        if status:
            where = " WHERE status = ?"
            parameters.append(status)
        parameters.append(max(1, min(int(limit), 200)))
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                f"SELECT task_id,user_input,status,output,created_at FROM tasks{where} ORDER BY created_at DESC,rowid DESC LIMIT ?",
                parameters,
            ).fetchall()
        return [dict(row) for row in rows]

    def add_feedback(
        self,
        task_id: str,
        rating: int | None = None,
        comment: str = "",
        correction: str | None = None,
    ) -> dict[str, Any]:
        if rating is not None and rating not in {1, 2, 3, 4, 5}:
            raise ValueError("评分必须是 1 到 5 的整数")
        if rating is None and correction is None and not comment.strip():
            raise ValueError("反馈不能全部为空")
        task = self.get_task(task_id)
        now = local_timestamp()
        with self._lock, self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO feedback(task_id,rating,comment,correction,created_at) VALUES (?,?,?,?,?)",
                (task_id, rating, comment.strip(), correction, now),
            )
            feedback_id = int(cursor.lastrowid)
            sample_cursor = connection.execute(
                """INSERT INTO training_samples(
                    task_id,input_text,predicted_output,expected_output,rating,feedback,sample_type,created_at
                ) VALUES (?,?,?,?,?,?,?,?)""",
                (
                    task_id, task["user_input"], task["output"], correction, rating,
                    comment.strip(), "correction" if correction is not None else "feedback", now,
                ),
            )
            sample_id = int(sample_cursor.lastrowid)
        return {"feedback_id": feedback_id, "sample_id": sample_id, "task_id": task_id}

    def add_verified_learning_sample(self, candidate_id: int, statement: str, automatic: bool = False) -> int:
        task_id = f"learning_{candidate_id}"
        with self._lock, self._connection() as connection:
            existing = connection.execute(
                "SELECT id FROM training_samples WHERE task_id = ?", (task_id,)
            ).fetchone()
            if existing:
                return int(existing["id"])
            cursor = connection.execute(
                """INSERT INTO training_samples(
                    task_id,input_text,predicted_output,expected_output,rating,feedback,sample_type,created_at
                ) VALUES (?,?,?,?,?,?,?,?)""",
                (
                    task_id, "请根据已复核资料生成准确回答", "", statement, None,
                    "verified_candidate", "verified_web" if automatic else "verified_user_review",
                    local_timestamp(),
                ),
            )
        return int(cursor.lastrowid)

    def training_sample_count(self) -> int:
        with self._lock, self._connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM training_samples WHERE expected_output IS NOT NULL OR rating >= 4"
            ).fetchone()
        return int(row[0])

    def export_jsonl(self, destination: str | Path) -> int:
        with self._lock, self._connection() as connection:
            rows = connection.execute("SELECT * FROM training_samples ORDER BY id").fetchall()
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                record = dict(row)
                try:
                    task = self.get_task(record["task_id"])
                    metadata = task.get("metadata", {})
                    for key in ("semantic_analysis", "model_plan", "model_evaluation", "creative"):
                        if key in metadata:
                            record[key] = metadata[key]
                except Exception:
                    pass
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return len(rows)
