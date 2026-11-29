from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator

from agent.utils import local_timestamp


class ArtifactStore:
    MEDIA_SUFFIXES = {
        ".png", ".jpg", ".jpeg", ".mp3", ".mp4", ".md", ".json", ".txt", ".jsonl",
        ".py", ".csv", ".yaml", ".yml", ".xml", ".html",
        ".docx", ".pdf", ".xlsx", ".xlsm", ".xls",
    }
    STATUSES = {"generated", "verified", "integrity_failed", "rejected", "archived"}

    def __init__(self, database_path: str | Path, allowed_roots: list[Path] | None = None) -> None:
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.allowed_roots = [root.resolve() for root in allowed_roots] if allowed_roots is not None else None
        self._lock = threading.RLock()
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT NOT NULL, version INTEGER NOT NULL,
                    kind TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL,
                    metadata TEXT NOT NULL, task_id TEXT, status TEXT NOT NULL,
                    created_at TEXT NOT NULL, PRIMARY KEY(artifact_id, version)
                )"""
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def register(self, path: str | Path, task_id: str | None = None, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        source = self._authorize(path, must_exist=True)
        if not source.is_file():
            raise FileNotFoundError(f"成果文件不存在：{source}")
        if source.suffix.casefold() not in self.MEDIA_SUFFIXES:
            raise ValueError(f"不支持的成果格式：{source.suffix}")
        details = dict(metadata or {})
        requested_id = details.get("lineage_id")
        if requested_id is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", str(requested_id)):
            raise ValueError("成果血缘 ID 只能包含字母、数字、点、下划线和短横线")
        lineage = str(source).casefold()
        artifact_id = str(requested_id or f"{source.stem}-{hashlib.sha256(lineage.encode()).hexdigest()[:10]}")
        digest = self._sha256(source)
        with self._lock, self._connection() as connection:
            version = connection.execute(
                "SELECT IFNULL(MAX(version),0)+1 FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()[0]
            record = {
                "artifact_id": artifact_id, "version": version,
                "kind": source.suffix.casefold().lstrip("."), "path": str(source),
                "sha256": digest, "metadata": details, "task_id": task_id,
                "status": "generated", "created_at": local_timestamp(),
            }
            connection.execute(
                "INSERT INTO artifacts VALUES (?,?,?,?,?,?,?,?,?)",
                (artifact_id, version, record["kind"], record["path"], digest,
                 json.dumps(details, ensure_ascii=False), task_id, record["status"], record["created_at"]),
            )
        return record

    def get(self, artifact_id: str, version: int | None = None) -> dict[str, Any]:
        with self._lock, self._connection() as connection:
            if version is None:
                row = connection.execute(
                    "SELECT * FROM artifacts WHERE artifact_id = ? ORDER BY version DESC LIMIT 1", (artifact_id,)
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT * FROM artifacts WHERE artifact_id = ? AND version = ?", (artifact_id, version)
                ).fetchone()
        if row is None:
            raise KeyError(f"成果不存在：{artifact_id} v{version}")
        return self._row(row)

    def list(self, kind: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        where = "WHERE kind = ?" if kind else ""
        parameters: list[Any] = [kind] if kind else []
        parameters.append(max(1, min(limit, 200)))
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                f"SELECT * FROM artifacts {where} ORDER BY created_at DESC,version DESC LIMIT ?", parameters
            ).fetchall()
        return [self._row(row) for row in rows]

    def update_status(self, artifact_id: str, version: int, status: str) -> None:
        if status not in self.STATUSES:
            raise ValueError(f"无效成果状态：{status}")
        with self._lock, self._connection() as connection:
            cursor = connection.execute(
                "UPDATE artifacts SET status = ? WHERE artifact_id = ? AND version = ?",
                (status, artifact_id, version),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"成果不存在：{artifact_id} v{version}")

    def verify(self, artifact_id: str, version: int | None = None) -> dict[str, Any]:
        record = self.get(artifact_id, version)
        try:
            path = self._authorize(record["path"])
            matches = path.is_file() and self._sha256(path) == record["sha256"]
        except (OSError, PermissionError):
            matches = False
        self.update_status(artifact_id, record["version"], "verified" if matches else "integrity_failed")
        return {
            **record, "status": "verified" if matches else "integrity_failed",
            "integrity_verified": matches,
            "scope": "只验证文件存在与 SHA-256 一致，不评价语义、事实或媒体质量",
        }

    def _authorize(self, path: str | Path, must_exist: bool = False) -> Path:
        source = Path(path).resolve(strict=must_exist)
        if self.allowed_roots is not None and not any(
            source == root or root in source.parents for root in self.allowed_roots
        ):
            raise PermissionError("成果路径不在允许的工作目录内")
        return source

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "artifact_id": row["artifact_id"], "version": row["version"], "kind": row["kind"],
            "path": row["path"], "sha256": row["sha256"],
            "metadata": json.loads(row["metadata"]), "task_id": row["task_id"],
            "status": row["status"], "created_at": row["created_at"],
        }

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
