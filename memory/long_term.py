from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterator
from contextlib import closing, contextmanager

from agent.utils import local_timestamp


class LongTermMemory:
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
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'user',
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category)")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at)")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._initialization_error is not None:
            raise RuntimeError(f"长期记忆数据库不可用：{self._initialization_error}")
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def add(self, content: str, category: str = "user", metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        content = content.strip()
        if not content:
            raise ValueError("记忆内容不能为空")
        if len(content) > 100_000:
            raise ValueError("单条记忆内容过长")
        now = local_timestamp()
        with self._lock, self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO memories(content, category, metadata, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (content, category.strip() or "user", json.dumps(metadata or {}, ensure_ascii=False), now, now),
            )
            item_id = int(cursor.lastrowid)
        return self.get(item_id)

    def get(self, item_id: int) -> dict[str, Any]:
        with self._lock, self._connection() as connection:
            row = connection.execute("SELECT * FROM memories WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(f"记忆不存在：{item_id}")
        return self._row_to_dict(row)

    def update(self, item_id: int, content: str, category: str | None = None) -> dict[str, Any]:
        if not content.strip():
            raise ValueError("记忆内容不能为空")
        current = self.get(item_id)
        with self._lock, self._connection() as connection:
            connection.execute(
                "UPDATE memories SET content = ?, category = ?, updated_at = ? WHERE id = ?",
                (content.strip(), category or current["category"], local_timestamp(), item_id),
            )
        return self.get(item_id)

    def delete(self, item_id: int) -> bool:
        with self._lock, self._connection() as connection:
            cursor = connection.execute("DELETE FROM memories WHERE id = ?", (item_id,))
        if cursor.rowcount == 0:
            raise KeyError(f"记忆不存在：{item_id}")
        return True

    def clear(self) -> int:
        with self._lock, self._connection() as connection:
            count = connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            connection.execute("DELETE FROM memories")
        return int(count)

    def search(
        self,
        query: str = "",
        category: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        parameters: list[Any] = []
        if query:
            clauses.append("(content LIKE ? ESCAPE '\\' OR category LIKE ? ESCAPE '\\')")
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            parameters.extend([f"%{escaped}%", f"%{escaped}%"])
        if category:
            clauses.append("category = ?")
            parameters.append(category)
        if start_time:
            clauses.append("created_at >= ?")
            parameters.append(start_time)
        if end_time:
            clauses.append("created_at <= ?")
            parameters.append(end_time)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        parameters.append(max(1, min(int(limit), 500)))
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                f"SELECT * FROM memories{where} ORDER BY updated_at DESC, id DESC LIMIT ?", parameters
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def export_data(self, destination: str | Path) -> int:
        path = Path(destination)
        records = self.search(limit=500)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.casefold() == ".jsonl":
            text = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records)
        else:
            text = json.dumps(records, ensure_ascii=False, indent=2)
        path.write_text(text, encoding="utf-8")
        return len(records)

    def import_data(self, source: str | Path) -> dict[str, int]:
        path = Path(source)
        if path.suffix.casefold() == ".jsonl":
            raw_items = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        else:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            raw_items = payload.get("items", []) if isinstance(payload, dict) else payload
        if not isinstance(raw_items, list):
            raise ValueError("记忆导入文件必须是数组或包含 items 数组")
        imported = 0
        skipped = 0
        for item in raw_items:
            if not isinstance(item, dict) or not str(item.get("content", "")).strip():
                skipped += 1
                continue
            self.add(str(item["content"]), str(item.get("category", "imported")), item.get("metadata", {}))
            imported += 1
        return {"imported": imported, "skipped": skipped}

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        try:
            metadata = json.loads(row["metadata"])
        except json.JSONDecodeError:
            metadata = {}
        return {
            "id": row["id"], "content": row["content"], "category": row["category"],
            "metadata": metadata, "created_at": row["created_at"], "updated_at": row["updated_at"],
        }
