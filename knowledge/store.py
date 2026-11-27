from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from agent.utils import local_timestamp


class KnowledgeStore:
    SUPPORTED_SUFFIXES = {".txt", ".json", ".jsonl", ".md", ".markdown"}

    def __init__(self, storage_path: str | Path) -> None:
        self.path = Path(storage_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialization_error: Exception | None = None
        try:
            self._items = self._load()
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            self._items = []
            self._initialization_error = exc

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        payload = json.loads(self.path.read_text(encoding="utf-8-sig"))
        items = payload.get("items", []) if isinstance(payload, dict) else payload
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise ValueError("知识库格式必须是数组或包含 items 数组")
        return items

    def _check_available(self) -> None:
        if self._initialization_error is not None:
            raise RuntimeError(f"知识库不可用：{self._initialization_error}")

    def _save(self) -> None:
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps({"version": 1, "items": self._items}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def add(self, title: str, content: str, tags: str = "", source: str = "manual") -> dict[str, Any]:
        self._check_available()
        if not title.strip() or not content.strip():
            raise ValueError("知识标题和内容不能为空")
        now = local_timestamp()
        item = {
            "id": max((int(entry.get("id", 0)) for entry in self._items), default=0) + 1,
            "title": title.strip(), "content": content.strip(), "tags": tags.strip(),
            "source": source, "created_at": now, "updated_at": now,
        }
        with self._lock:
            self._items.append(item)
            self._save()
        return dict(item)

    def update(self, item_id: int, title: str, content: str, tags: str = "") -> dict[str, Any]:
        self._check_available()
        if not title.strip() or not content.strip():
            raise ValueError("知识标题和内容不能为空")
        with self._lock:
            for item in self._items:
                if int(item.get("id", -1)) == item_id:
                    item.update(title=title.strip(), content=content.strip(), tags=tags.strip(), updated_at=local_timestamp())
                    self._save()
                    return dict(item)
        raise KeyError(f"知识不存在：{item_id}")

    def delete(self, item_id: int) -> bool:
        self._check_available()
        with self._lock:
            original_count = len(self._items)
            self._items = [item for item in self._items if int(item.get("id", -1)) != item_id]
            if len(self._items) == original_count:
                raise KeyError(f"知识不存在：{item_id}")
            self._save()
        return True

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        self._check_available()
        terms = [term.casefold() for term in query.split() if term.strip()]
        if not terms:
            raise ValueError("知识检索关键词不能为空")
        matches: list[tuple[int, dict[str, Any]]] = []
        for item in self._items:
            haystack = f"{item.get('title', '')} {item.get('content', '')} {item.get('tags', '')}".casefold()
            if all(term in haystack for term in terms):
                score = sum(haystack.count(term) for term in terms)
                matches.append((score, dict(item)))
        matches.sort(key=lambda pair: (-pair[0], int(pair[1].get("id", 0))))
        return [item for _, item in matches[: max(1, min(limit, 100))]]

    def import_file(self, source: str | Path) -> dict[str, Any]:
        self._check_available()
        path = Path(source)
        if path.suffix.casefold() not in self.SUPPORTED_SUFFIXES:
            raise ValueError("仅支持 TXT、JSON、JSONL、Markdown 文件")
        text = path.read_text(encoding="utf-8-sig")
        source_name = str(path)
        entries: list[dict[str, str]] = []
        if path.suffix.casefold() in {".txt", ".md", ".markdown"}:
            entries.append({"title": path.stem, "content": text, "tags": "imported"})
        elif path.suffix.casefold() == ".jsonl":
            for line in text.splitlines():
                if line.strip():
                    entries.append(self._normalize_import(json.loads(line)))
        else:
            payload = json.loads(text)
            raw_items = payload.get("items", []) if isinstance(payload, dict) else payload
            if isinstance(raw_items, dict):
                raw_items = [raw_items]
            if not isinstance(raw_items, list):
                raise ValueError("JSON 知识文件必须是对象或数组")
            entries.extend(self._normalize_import(item) for item in raw_items)
        ids = [self.add(item["title"], item["content"], item.get("tags", "imported"), source_name)["id"] for item in entries]
        return {"imported": len(ids), "ids": ids, "source": source_name}

    @staticmethod
    def _normalize_import(item: Any) -> dict[str, str]:
        if not isinstance(item, dict):
            raise ValueError("每条 JSON 知识都必须是对象")
        title = str(item.get("title", "未命名知识"))
        content = str(item.get("content", "")).strip()
        if not content:
            raise ValueError("导入知识缺少 content")
        return {"title": title, "content": content, "tags": str(item.get("tags", "imported"))}

    def list_all(self) -> list[dict[str, Any]]:
        self._check_available()
        return [dict(item) for item in self._items]
