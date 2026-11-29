from __future__ import annotations

from pathlib import Path


class PathPolicy:
    def __init__(self, workspace: str | Path, allowed_directories: list[str | Path]) -> None:
        self.workspace = Path(workspace).resolve()
        self.allowed = tuple(dict.fromkeys(Path(item).resolve() for item in allowed_directories))
        if not self.allowed:
            raise ValueError("至少配置一个允许访问的目录")

    def resolve(self, user_path: str | Path, must_exist: bool = False) -> Path:
        if not isinstance(user_path, (str, Path)) or not str(user_path).strip():
            raise ValueError("文件路径不能为空")
        supplied = Path(user_path)
        if not supplied.is_absolute() and supplied.parts:
            for root in self.allowed:
                if supplied.parts[0].casefold() == root.name.casefold():
                    rooted = (root.parent / supplied).resolve(strict=False)
                    if self._is_within(rooted, root):
                        if must_exist and not rooted.exists():
                            raise FileNotFoundError(f"文件不存在：{supplied}")
                        return rooted
        candidate = supplied if supplied.is_absolute() else self.workspace / supplied
        resolved = candidate.resolve(strict=False)
        if not any(self._is_within(resolved, root) for root in self.allowed):
            raise PermissionError(f"拒绝访问允许目录之外的路径：{supplied}")
        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"文件不存在：{supplied}")
        return resolved

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False
