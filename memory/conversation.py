from __future__ import annotations

import sqlite3
import threading
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator

from agent.utils import local_timestamp


class ConversationMemory:
    def __init__(
        self,
        database_path: str | Path,
        compress_threshold: int = 40,
        keep_recent: int = 10,
        summary_max_chars: int = 2000,
    ) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.compress_threshold = max(compress_threshold, keep_recent + 2)
        self.keep_recent = keep_recent
        self.summary_max_chars = summary_max_chars
        self.session_id = uuid.uuid4().hex[:12]
        self.last_compression: dict[str, Any] | None = None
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
                """CREATE TABLE IF NOT EXISTS conversation_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL, kind TEXT NOT NULL,
                    task_id TEXT, compressed INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS conversation_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                    first_event_id INTEGER NOT NULL, last_event_id INTEGER NOT NULL,
                    event_count INTEGER NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
                )"""
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_conversation_session ON conversation_events(session_id,id)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_conversation_compressed ON conversation_events(compressed,id)")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._initialization_error is not None:
            raise RuntimeError(f"对话记忆数据库不可用：{self._initialization_error}")
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def record(self, role: str, content: str, kind: str = "dialogue", task_id: str | None = None) -> int:
        if not isinstance(content, str):
            content = str(content)
        with self._lock, self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO conversation_events(session_id,role,content,kind,task_id,created_at) VALUES (?,?,?,?,?,?)",
                (self.session_id, role, content, kind, task_id, local_timestamp()),
            )
            event_id = int(cursor.lastrowid)
        if kind != "compression":
            self.last_compression = self.compress()
        else:
            self.last_compression = None
        return event_id

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM conversation_events ORDER BY id DESC LIMIT ?", (max(1, min(limit, 500)),)
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def search(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM conversation_events WHERE content LIKE ? ESCAPE '\\' ORDER BY id DESC LIMIT ?",
                (f"%{escaped}%", max(1, min(limit, 100))),
            ).fetchall()
        return [dict(row) for row in rows]

    def compress(self) -> dict[str, Any] | None:
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM conversation_events WHERE compressed = 0 ORDER BY id"
            ).fetchall()
            if len(rows) < self.compress_threshold:
                return None
            selected = rows[: -self.keep_recent]
            if not selected:
                return None
            summary = self._summarize(selected)
            cursor = connection.execute(
                """INSERT INTO conversation_summaries(
                    session_id,first_event_id,last_event_id,event_count,content,created_at
                ) VALUES (?,?,?,?,?,?)""",
                (self.session_id, selected[0]["id"], selected[-1]["id"], len(selected), summary, local_timestamp()),
            )
            connection.executemany(
                "UPDATE conversation_events SET compressed = 1 WHERE id = ?",
                [(row["id"],) for row in selected],
            )
        return {
            "summary_id": int(cursor.lastrowid), "event_count": len(selected),
            "first_event_id": selected[0]["id"], "last_event_id": selected[-1]["id"],
            "content": summary,
        }

    def _summarize(self, rows: list[sqlite3.Row]) -> str:
        lines = [
            f"压缩摘要：{len(rows)} 条原始事件；时间 {rows[0]['created_at']} 至 {rows[-1]['created_at']}。",
            "摘要由本地抽取规则生成，原始事件保留，不视为模型语义总结。",
        ]
        used = sum(len(line) for line in lines)
        for row in rows:
            remaining = self.summary_max_chars - used
            if remaining <= 20:
                lines.append("……更多内容请检索原始事件。")
                break
            content = row["content"].replace("\n", " ")
            line = f"#{row['id']} {row['role']}: {content[: min(160, remaining)]}"
            lines.append(line[:remaining])
            used += len(line)
        return "\n".join(lines)[: self.summary_max_chars]

    def events_for_summary(self, first_event_id: int, last_event_id: int) -> list[dict[str, Any]]:
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM conversation_events WHERE id BETWEEN ? AND ? ORDER BY id",
                (first_event_id, last_event_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_summary(self, summary_id: int, content: str) -> None:
        if not content.strip():
            raise ValueError("摘要不能为空")
        with self._lock, self._connection() as connection:
            connection.execute(
                "UPDATE conversation_summaries SET content = ? WHERE id = ?",
                (content, summary_id),
            )

    def summaries(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM conversation_summaries ORDER BY id DESC LIMIT ?", (max(1, min(limit, 100)),)
            ).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connection() as connection:
            events = connection.execute("SELECT COUNT(*) FROM conversation_events").fetchone()[0]
            compressed = connection.execute("SELECT COUNT(*) FROM conversation_events WHERE compressed = 1").fetchone()[0]
            summaries = connection.execute("SELECT COUNT(*) FROM conversation_summaries").fetchone()[0]
        return {"events": events, "compressed_events": compressed, "summaries": summaries, "session_id": self.session_id}
