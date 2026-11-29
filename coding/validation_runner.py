from __future__ import annotations

import os
import runpy
import sys
import tempfile
import traceback
import unittest
import unittest.mock
from pathlib import Path


def main() -> int:
    source = Path(sys.argv[1]).resolve()
    temporary = Path(sys.argv[2]).resolve()
    mode = sys.argv[3]
    entrypoint = sys.argv[4]
    sys.dont_write_bytecode = True
    tempfile.tempdir = str(temporary)
    os.chdir(temporary)
    sys.path.insert(0, str(source))
    sys.path.insert(0, str((source / entrypoint).parent))
    read_roots = (source, temporary, Path(sys.base_prefix).resolve(), Path(sys.executable).resolve().parent)
    local_modules = {path.stem for path in source.rglob("*.py")} | {"tests", "__future__"}
    local_modules.update(path.name for path in source.iterdir() if path.is_dir())
    blocked_modules = {
        "ctypes", "subprocess", "multiprocessing", "socket", "shutil", "ssl", "asyncio",
        "http", "urllib", "requests", "webbrowser", "ftplib", "telnetlib", "smtplib", "xmlrpc",
        "venv", "ensurepip", "pip",
    }
    allowed_modules = set(sys.stdlib_module_names) - blocked_modules
    blocked_events = {
        "os.system", "os.popen", "os.execv", "os.execve", "os.execl", "os.execle", "os.execlp",
        "os.spawnv", "os.spawnve", "os.spawnl", "os.spawnle", "os.startfile", "os.chdir", "os.chroot",
        "os.kill", "os.symlink", "os.link", "sys.addaudithook",
    }

    def authorize(value, write: bool = False) -> None:
        if isinstance(value, int):
            return
        path = Path(os.fsdecode(value)).resolve()
        if path.name.casefold() in {".env", "id_rsa", "id_ed25519"} or path.suffix.casefold() == ".pem":
            raise PermissionError("验证器拒绝访问敏感文件")
        if write:
            try:
                path.relative_to(temporary)
            except ValueError as exc:
                raise PermissionError(f"验证器拒绝写入临时目录外的路径：{path}") from exc
            return
        for root in read_roots:
            try:
                path.relative_to(root)
                return
            except ValueError:
                continue
        raise PermissionError(f"验证器拒绝读取未授权路径：{path}")

    def audit(event: str, arguments: tuple) -> None:
        if event in blocked_events or event.startswith(("subprocess.", "socket.")):
            raise PermissionError(f"验证器禁止操作：{event}")
        if event == "import":
            root = str(arguments[0]).partition(".")[0]
            if root not in allowed_modules and root not in local_modules:
                raise ImportError(f"验证器不允许导入模块：{root}")
        elif event == "open":
            path, mode, flags = arguments
            mode = mode if isinstance(mode, str) else "r"
            flags = flags if isinstance(flags, int) else 0
            write = any(character in mode for character in "wax+") or bool(
                flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC)
            )
            authorize(path, write)
        elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod"}:
            authorize(arguments[0], write=True)
        elif event in {"os.rename", "os.replace"}:
            authorize(arguments[0], write=True)
            authorize(arguments[1], write=True)

    sys.addaudithook(audit)
    try:
        if mode == "smoke":
            sys.argv = [entrypoint]
            entry_path = source / entrypoint
            if "/" in entrypoint and (entry_path.parent / "__init__.py").is_file():
                runpy.run_module(entrypoint.removesuffix(".py").replace("/", "."), run_name="__main__")
            else:
                runpy.run_path(str(entry_path), run_name="__main__")
        else:
            suite = unittest.defaultTestLoader.discover(str(source / "tests"))
            result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
            return 0 if result.wasSuccessful() else 1
        return 0
    except SystemExit as exc:
        return int(exc.code or 0)
    except BaseException:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
