from __future__ import annotations

import json
import sqlite3
import threading
from collections import OrderedDict
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from agent.utils import local_timestamp
from reasoning.retrieval import lexical_similarity


@dataclass(slots=True)
class WorkingSet:
    active_text: str
    warm_summaries: list[str]
    cold_matches: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def prompt(self) -> str:
        sections = ["【当前活跃内容】\n" + self.active_text]
        if self.warm_summaries:
            sections.append("【CPU 温缓存摘要】\n" + "\n".join(self.warm_summaries))
        if self.cold_matches:
            sections.append("【磁盘冷存储相关内容】\n" + "\n".join(
                f"- {item['summary']}" for item in self.cold_matches
            ))
        return "\n\n".join(sections)


class TieredContextStore:
    def __init__(self, database_path: str | Path) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS context_segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
                    content TEXT NOT NULL, summary TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL,
                    last_used TEXT NOT NULL
                )"""
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_context_kind ON context_segments(kind,id)")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def add(self, kind: str, content: str, summary: str, metadata: dict[str, Any] | None = None) -> int:
        if not content.strip() or not summary.strip():
            raise ValueError("冷存储内容与摘要不能为空")
        now = local_timestamp()
        with self._lock, self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO context_segments(kind,content,summary,metadata,created_at,last_used) VALUES (?,?,?,?,?,?)",
                (kind, content, summary, json.dumps(metadata or {}, ensure_ascii=False), now, now),
            )
        return int(cursor.lastrowid)

    def search(self, query: str = "", kind: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        clauses = ["(content LIKE ? ESCAPE '\\' OR summary LIKE ? ESCAPE '\\')"] if query else []
        parameters: list[Any] = [f"%{escaped}%", f"%{escaped}%"] if query else []
        if kind:
            clauses.append("kind = ?")
            parameters.append(kind)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        parameters.append(max(1, min(limit, 50)))
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                f"SELECT * FROM context_segments{where} ORDER BY last_used DESC,id DESC LIMIT ?", parameters
            ).fetchall()
            if query:
                now = local_timestamp()
                connection.executemany(
                    "UPDATE context_segments SET last_used = ? WHERE id = ?",
                    [(now, row["id"]) for row in rows],
                )
        return [dict(row) for row in rows]


class TieredContextManager:
    def __init__(
        self,
        store: TieredContextStore,
        hot_token_budget: int = 4096,
        warm_items: int = 3,
        cold_matches: int = 4,
        cache_items: int = 32,
    ) -> None:
        self.store = store
        self.hot_token_budget = hot_token_budget
        self.warm_items = warm_items
        self.cold_matches = cold_matches
        self.cache_items = cache_items
        self._warm_cache: OrderedDict[int, str] = OrderedDict()
        self._lock = threading.RLock()

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, len(text) // 3)

    def add(self, kind: str, content: str, summary: str, metadata: dict[str, Any] | None = None) -> int:
        item_id = self.store.add(kind, content, summary, metadata)
        with self._lock:
            self._warm_cache[item_id] = summary
            self._warm_cache.move_to_end(item_id)
            while len(self._warm_cache) > self.cache_items:
                self._warm_cache.popitem(last=False)
        return item_id

    def build(self, query: str, active_text: str, kind: str | None = None) -> WorkingSet:
        active = self._truncate(active_text, self.hot_token_budget)
        with self._lock:
            warm = list(self._warm_cache.values())[-self.warm_items :]
        cold = self.store.search(query, kind, self.cold_matches) if query else []
        return WorkingSet(active, warm, cold, {
            "hot_token_budget": self.hot_token_budget,
            "estimated_hot_tokens": self.estimate_tokens(active),
            "warm_items": len(warm), "cold_matches": len(cold),
            "strategy": "gpu_hot_cpu_warm_disk_cold",
        })

    def _truncate(self, text: str, token_budget: int) -> str:
        maximum = token_budget * 3
        if len(text) <= maximum:
            return text
        return text[:maximum] + "\n[超出热上下文部分已留在温/冷存储]"

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "hot_token_budget": self.hot_token_budget,
                "warm_cache_items": len(self._warm_cache),
                "warm_items_per_query": self.warm_items,
                "cold_matches_per_query": self.cold_matches,
                "strategy": "gpu_hot_cpu_warm_disk_cold",
            }
