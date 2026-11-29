from __future__ import annotations

import hashlib
import shutil
import time
import zipfile
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url: str, destination: str | Path, expected_sha256: str | None = None) -> Path:
    target = Path(destination)
    if target.is_file():
        if expected_sha256 is None or file_sha256(target) == expected_sha256:
            return target
        raise ValueError(f"目标文件已存在但哈希不一致，请人工确认：{target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    last_error: Exception | None = None
    for attempt in range(12):
        current = partial.stat().st_size if partial.exists() else 0
        try:
            request = Request(url, headers={"Range": f"bytes={current}-"} if current else {})
            with urlopen(request, timeout=60) as response:
                status = response.status
                if status == 416:
                    if expected_sha256 and partial.is_file() and file_sha256(partial) == expected_sha256:
                        partial.replace(target)
                        return target
                    partial.unlink(missing_ok=True)
                    raise OSError("服务端拒绝了断点位置，已重新下载")
                append = bool(current and status == 206)
                with partial.open("ab" if append else "wb") as output:
                    if not append:
                        current = 0
                    while True:
                        block = response.read(8 * 1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                        current += len(block)
            if expected_sha256 and file_sha256(partial) != expected_sha256:
                raise OSError("下载内容校验失败，保留断点供继续修复")
            partial.replace(target)
            return target
        except HTTPError as exc:
            if exc.code == 416:
                total = str(exc.headers.get("Content-Range", "")).partition("/")[2]
                if expected_sha256 and partial.is_file() and file_sha256(partial) == expected_sha256:
                    partial.replace(target)
                    return target
                if total.isdigit() and partial.stat().st_size == int(total):
                    partial.replace(target)
                    return target
                partial.unlink(missing_ok=True)
            last_error = exc
            print(f"下载重试 {attempt + 1}/12：{type(exc).__name__}: {exc}", flush=True)
        except Exception as exc:
            last_error = exc
            print(f"下载重试 {attempt + 1}/12：{type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(30, 2 * (attempt + 1)))
    raise RuntimeError(f"下载失败：{url}：{last_error}")


def safe_extract_zip(archive: str | Path, destination: str | Path) -> Path:
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        if sum(member.file_size for member in package.infolist()) > 2_000_000_000:
            raise ValueError("压缩包解压后超过 2GB 限制")
        for member in package.infolist():
            if member.is_dir():
                continue
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts or any(":" in part for part in relative.parts):
                raise ValueError(f"压缩包包含不安全路径：{member.filename}")
            target = (root / Path(*relative.parts)).resolve()
            target.relative_to(root)
            if target.exists():
                raise FileExistsError(f"解压目标已存在，停止覆盖：{target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    return root
