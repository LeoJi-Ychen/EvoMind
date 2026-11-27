from __future__ import annotations

from collections.abc import Iterator

from tools.base import BaseTool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool, replace: bool = False, enabled: bool = True) -> None:
        if not isinstance(tool, BaseTool):
            raise TypeError("注册对象必须实现 BaseTool")
        name = tool.name.strip().casefold()
        if not name:
            raise ValueError("工具名称不能为空")
        if name in self._tools and not replace:
            raise ValueError(f"工具已注册：{name}")
        if enabled:
            self._tools[name] = tool
        else:
            self._tools.pop(name, None)

    def get(self, name: str) -> BaseTool:
        try:
            return self._tools[name.casefold()]
        except KeyError as exc:
            raise KeyError(f"工具不存在或已禁用：{name}") from exc

    def unregister(self, name: str) -> None:
        self._tools.pop(name.casefold(), None)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def __iter__(self) -> Iterator[BaseTool]:
        return iter(self._tools.values())
