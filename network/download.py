from __future__ import annotations

import hashlib
import time
import urllib.request
from pathlib import Path


def download_verified(
    url: str,
    destination: str | Path,
    expected_size: int,
    expected_sha256: str | None = None,
    retries: int = 5,
) -> Path:
    if not url.startswith("https://"):
        raise ValueError("仅允许 HTTPS 模型下载地址")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".download")
    for attempt in range(1, retries + 1):
        try:
            current = 0
            with urllib.request.urlopen(url, timeout=180) as response, temporary.open("wb") as output:
                while True:
                    block = response.read(8 * 1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    current += len(block)
                    if current % (64 * 1024 * 1024) < 8 * 1024 * 1024:
                        print(f"下载 {target.name}：{current}/{expected_size}", flush=True)
            if current != expected_size:
                raise IOError(f"文件大小不一致：{current}/{expected_size}")
            digest = hashlib.sha256()
            with temporary.open("rb") as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            actual_sha256 = digest.hexdigest()
            if expected_sha256 and actual_sha256 != expected_sha256:
                raise IOError("SHA-256 与官方元数据不一致")
            temporary.replace(target)
            print(f"模型文件验收完成：{target}；SHA-256={actual_sha256}", flush=True)
            return target
        except Exception as exc:
            print(f"下载重试 {attempt}/{retries}：{exc}", flush=True)
            temporary.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(30, attempt * 3)
            )
    raise IOError(f"模型文件下载或完整性验收失败：{url}")
