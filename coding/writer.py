from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from coding.validation import CodeValidator
from models.generative import BaseGenerativeModel, GenerationRequest
from multimodal.errors import MediaGenerationError


@dataclass(slots=True)
class CodeFileSpec:
    path: str
    purpose: str
    interfaces: str
    entrypoint: bool = False
    signatures: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path, "purpose": self.purpose,
            "public_interfaces": self.interfaces, "entrypoint": self.entrypoint,
            "signatures": self.signatures,
        }


class CodeWriter:
    def __init__(
        self,
        model_provider: Callable[[], BaseGenerativeModel],
        raw_directory: str | Path = "data/media",
        max_files: int = 12,
        max_chunks_per_file: int = 12,
        chunk_tokens: int = 1024,
        execute_tests: bool = False,
        validation_no_progress_seconds: float = 60.0,
    ) -> None:
        self.model_provider = model_provider
        self.raw_directory = Path(raw_directory)
        self.max_files = max_files
        self.max_chunks_per_file = max_chunks_per_file
        self.chunk_tokens = chunk_tokens
        self.execute_tests = execute_tests
        self.validation_no_progress_seconds = validation_no_progress_seconds

    def write(
        self,
        requirement: str,
        destination: str | Path,
        min_lines: int = 0,
        target_lines: int = 300,
        language: str = "python",
        with_tests: bool = True,
        progress: Callable[[str], None] | None = None,
        task_id: str | None = None,
        entrypoint: str | None = None,
        resume: bool = False,
        regenerate: list[str] | None = None,
    ) -> dict[str, Any]:
        if not requirement.strip():
            raise ValueError("代码需求不能为空")
        if not 0 <= min_lines <= 4000 or not 100 <= target_lines <= 4000:
            raise ValueError("代码行数目标必须位于 100 到 4000，且最小行数不能为负")
        if language.casefold() not in {"python", "py"}:
            raise MediaGenerationError("CODE_LANGUAGE_UNSUPPORTED", "当前完整项目生成器仅开放 Python；其他语言必须提供对应验证器", "code_language")
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        task_id = task_id or uuid.uuid4().hex[:12]
        raw = self.raw_directory / task_id
        raw.mkdir(parents=True, exist_ok=True)
        self._raw_task = raw
        model = self.model_provider()
        records = []
        plan: dict[str, Any] = {}
        specifications: list[CodeFileSpec] = []
        manifest_path = destination / "code_project.json"
        try:
            if resume:
                if progress:
                    progress("读取原计划并复用哈希一致的已验证文件")
                try:
                    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if not isinstance(saved, dict) or not isinstance(saved.get("plan"), dict):
                        raise ValueError("断点缺少项目计划")
                    plan = saved["plan"]
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    raise MediaGenerationError(
                        "CODE_RESUME_INVALID", f"无法读取代码项目断点：{exc}", "code_resume",
                    ) from exc
                if not isinstance(plan, dict) or plan.get("target_lines") != target_lines or plan.get("minimum_lines") != min_lines:
                    raise MediaGenerationError(
                        "CODE_RESUME_INVALID", "断点计划或代码行数要求已变化，不能静默覆盖原项目", "code_resume",
                    )
                specifications = self._specifications(plan, with_tests)
                records = self._resume_records(destination, specifications, manifest_path)
                if regenerate:
                    selected = set(regenerate)
                    if not selected.issubset({item.path for item in specifications}):
                        raise MediaGenerationError("CODE_RESUME_INVALID", "待重新生成的文件不在原项目计划中", "code_resume")
                    records = [record for record in records if record["path"] not in selected]
            else:
                if progress:
                    progress("规划项目文件、公共接口与测试契约")
                plan = self._plan(
                    model,
                    requirement + (f"\n项目入口文件必须命名为：{entrypoint}" if entrypoint else ""),
                    min_lines, target_lines, with_tests,
                )
                plan["entrypoint"] = entrypoint or plan.get("entrypoint", "main.py")
                plan["target_lines"] = target_lines
                plan["minimum_lines"] = min_lines
                plan["with_tests"] = with_tests
                (raw / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
                specifications = self._specifications(plan, with_tests)
            for index, specification in enumerate(specifications, 1):
                if any(record["path"] == specification.path for record in records):
                    if progress:
                        progress(f"复用已验证文件 {specification.path}（{index}/{len(specifications)}）")
                    continue
                code, chunks = self._generate_file(
                    model, requirement, plan, specification, index, len(specifications), progress,
                    self._dependency_context(destination, specification, records),
                )
                target = (destination / specification.path).resolve()
                target.relative_to(destination.resolve())
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(code if code.endswith("\n") else code + "\n", encoding="utf-8")
                record = {
                    **specification.to_dict(), "lines": len(code.splitlines()), "chunks": chunks,
                    "meaningful_lines": self._meaningful_lines(code),
                    "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                    "syntax": "pending",
                }
                records.append(record)
                try:
                    self._validate_file(specification, code)
                    record["syntax"] = "passed"
                except MediaGenerationError as exc:
                    record["syntax"] = "failed"
                    record["error"] = str(exc)
                    raise
                self._save_manifest(manifest_path, plan, records, "generating", target_lines)
            total_lines = sum(record["lines"] for record in records)
            meaningful_lines = sum(record["meaningful_lines"] for record in records)
            if meaningful_lines < min_lines:
                raise MediaGenerationError(
                    "CODE_GENERATION_INCOMPLETE",
                    f"项目只有 {meaningful_lines} 行有效代码，未达到明确要求的 {min_lines} 行；未用空注释、文档字符串或重复代码凑数",
                    "code_length_validation",
                )
            verification = self._verify_project(destination, specifications, with_tests, progress) if self.execute_tests else None
            if verification and not verification["success"]:
                verification = self._repair_and_verify(
                    model, destination, specifications, records, verification, with_tests, min_lines, progress,
                )
            total_lines = sum(record["lines"] for record in records)
            meaningful_lines = sum(record["meaningful_lines"] for record in records)
            result = {
                "path": str(destination / self._entrypoint(specifications)),
                "project_directory": str(destination), "metadata_path": str(manifest_path),
                "files": records, "file_count": len(records), "total_lines": total_lines,
                "meaningful_lines": meaningful_lines,
                "chunks": sum(record["chunks"] for record in records),
                "model_architecture": model.architecture,
                "validation": verification or {
                    "python_ast": "passed", "file_contracts": "passed",
                    "tests_generated": with_tests, "execution": "not_run",
                },
                "raw_data_directory": str(raw),
                "notice": (
                    "代码已按文件契约生成，并通过语法、接口及受限本地运行验证；仍需人工评审和独立任务验收。"
                    if self.execute_tests else
                    "代码已按文件契约生成并通过 Python 语法与完整性检查；未自动安装依赖或执行不可信代码，仍需运行测试和人工评审。"
                ),
            }
            self._save_manifest(manifest_path, plan, records, "completed", target_lines, result["validation"])
            result["formatted"] = f"已生成 {len(records)} 个代码文件，共 {total_lines} 行（有效代码 {meaningful_lines} 行）；主入口：{result['path']}"
            return result
        except MediaGenerationError as exc:
            if resume and not records:
                raise
            status = "validation_failed" if exc.code == "CODE_VALIDATION_FAILED" else "incomplete"
            self._save_manifest(manifest_path, plan, records, status, target_lines, {
                "error": str(exc), "code": exc.code,
                "execution": "failed" if exc.code == "CODE_VALIDATION_FAILED" else "not_run",
                "pending_files": [item.path for item in specifications if item.path not in {
                    record["path"] for record in records if record.get("syntax") == "passed"
                }],
                "raw_data_directory": str(raw),
            })
            raise
        except Exception as exc:
            if resume and not records:
                raise
            self._save_manifest(manifest_path, plan, records, "incomplete", target_lines, {
                "error": str(exc), "execution": "not_run", "raw_data_directory": str(raw),
            })
            raise

    @staticmethod
    def _dependency_context(
        destination: Path, specification: CodeFileSpec, records: list[dict[str, Any]],
    ) -> str:
        sections = []
        remaining = 12_000
        for record in records:
            path = record.get("path", "")
            if not path.endswith(".py") or path == specification.path:
                continue
            if specification.entrypoint and path.startswith("tests/"):
                continue
            source = destination / path
            if not source.is_file() or remaining <= 0:
                continue
            content = source.read_text(encoding="utf-8")[:min(6000, remaining)]
            sections.append(f"文件 {path}：\n{content}")
            remaining -= len(content)
        return "\n\n".join(sections)

    def _resume_records(
        self, destination: Path, specifications: list[CodeFileSpec], manifest_path: Path,
    ) -> list[dict[str, Any]]:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous = payload.get("files", [])
        if not isinstance(previous, list):
            raise MediaGenerationError("CODE_RESUME_INVALID", "断点文件清单无效", "code_resume")
        restored = []
        for specification in specifications:
            record = next((item for item in previous if item.get("path") == specification.path), None)
            if not isinstance(record, dict) or record.get("syntax") != "passed":
                continue
            target = (destination / specification.path).resolve()
            target.relative_to(destination.resolve())
            if not target.is_file():
                continue
            code = target.read_text(encoding="utf-8")
            if hashlib.sha256(code.encode("utf-8")).hexdigest() != record.get("sha256"):
                raise MediaGenerationError(
                    "CODE_RESUME_INVALID", f"{specification.path} 已被修改，拒绝用断点覆盖", "code_resume",
                )
            self._validate_file(specification, code)
            restored.append({
                **record, **specification.to_dict(),
                "meaningful_lines": self._meaningful_lines(code),
            })
        return restored

    def _verify_project(
        self, destination: Path, specifications: list[CodeFileSpec], with_tests: bool,
        progress: Callable[[str], None] | None,
    ) -> dict[str, Any]:
        validator = CodeValidator(self.raw_directory.parent / "tmp", self.validation_no_progress_seconds)
        try:
            report = validator.verify(
                destination, self._entrypoint(specifications), run_tests=with_tests, progress=progress,
            )
        except MediaGenerationError as exc:
            return {"success": False, "error": str(exc), "output_tail": str(exc)}
        report.update({
            "python_ast": "passed", "file_contracts": "passed", "tests_generated": with_tests,
            "execution": "restricted_validation_passed" if report["success"] else "restricted_validation_failed",
        })
        return report

    def _repair_and_verify(
        self, model: BaseGenerativeModel, destination: Path,
        specifications: list[CodeFileSpec], records: list[dict[str, Any]],
        verification: dict[str, Any], with_tests: bool, min_lines: int,
        progress: Callable[[str], None] | None,
    ) -> dict[str, Any]:
        failure = verification.get("error", "运行验证失败")
        for mode in ("smoke", "tests"):
            record = verification.get(mode, {})
            if record.get("returncode"):
                failure += "\n" + record.get("output_tail", "")
        if not failure.strip():
            failure = verification.get("output_tail", "未知运行错误")
        tests = "\n\n".join(
            f"文件 {path.name}：\n{path.read_text(encoding='utf-8')}"
            for path in sorted((destination / "tests").glob("test_*.py"))
        )[:7000] if (destination / "tests").is_dir() else ""
        raw = getattr(self, "_raw_task", destination)
        targets = self._repair_targets(destination, specifications, failure)
        for specification in specifications:
            if specification.path not in targets:
                continue
            if not specification.path.endswith(".py"):
                continue
            record = next(item for item in records if item["path"] == specification.path)
            target = destination / specification.path
            previous = target.read_text(encoding="utf-8")
            (raw / f"{specification.path.replace('/', '_')}_before_test_repair.txt").write_text(previous, encoding="utf-8")
            if specification.path.endswith("__init__.py") and not specification.signatures and specification.interfaces.strip().casefold() in {"", "无", "none", "package marker"}:
                continue
            if progress:
                progress(f"依据真实测试日志修复 {specification.path}（仅一轮）")
            repaired, chunks = self._repair_file(
                model, specification, previous, record["chunks"],
                failure + "\n相关测试原文：\n" + tests
                + "\n其他已实现文件（必须导入复用，不得重复定义）：\n"
                + self._dependency_context(destination, specification, records),
            )
            if specification.path.startswith("tests/"):
                self._preserve_test_strength(specification, previous, repaired)
            record.update({
                "previous_sha256": record["sha256"],
                "sha256": hashlib.sha256(repaired.encode("utf-8")).hexdigest(),
                "lines": len(repaired.splitlines()), "meaningful_lines": self._meaningful_lines(repaired),
                "chunks": chunks, "syntax": "passed", "test_repairs": record.get("test_repairs", 0) + 1,
            })
            target.write_text(repaired, encoding="utf-8")
        verified = self._verify_project(destination, specifications, with_tests, progress)
        verified["test_repair_attempted"] = True
        verified["repair_targets"] = sorted(targets)
        if sum(record["meaningful_lines"] for record in records) < min_lines:
            raise MediaGenerationError(
                "CODE_GENERATION_INCOMPLETE", "测试修复后有效代码行数低于用户明确要求", "code_length_validation",
            )
        if not verified["success"]:
            detail = next(
                (item.get("output_tail", "") for item in (verified.get("smoke"), verified.get("tests")) if item),
                verified.get("error", ""),
            )
            raise MediaGenerationError(
                "CODE_VALIDATION_FAILED",
                f"一轮测试驱动修复后仍未通过实际验证：{verified.get('error', '')}\n{detail[-1500:]}",
                "code_execution",
            )
        return verified

    @staticmethod
    def _repair_targets(
        destination: Path, specifications: list[CodeFileSpec], failure: str,
    ) -> set[str]:
        paths = set()
        for match in re.findall(r'File "([^"]+\.py)"', failure):
            try:
                relative = Path(match).resolve().relative_to(destination.resolve()).as_posix()
            except (ValueError, OSError):
                continue
            if (destination / relative).is_file():
                paths.add(relative)
        test_paths = {path for path in paths if path.startswith("tests/")}
        if test_paths and any(token in failure for token in ("not in the subpath", "临时目录外", "验证器拒绝写入")):
            return test_paths
        if paths:
            return paths
        return {
            item.path for item in specifications
            if item.path.endswith(".py") and not item.path.endswith("__init__.py")
        }

    @staticmethod
    def _preserve_test_strength(specification: CodeFileSpec, before: str, after: str) -> None:
        def metrics(code: str) -> tuple[int, int]:
            tree = ast.parse(code)
            tests = sum(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_") for node in ast.walk(tree))
            assertions = sum(
                isinstance(node, ast.Assert)
                or isinstance(node, ast.Attribute) and node.attr.startswith("assert")
                for node in ast.walk(tree)
            )
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert) and isinstance(node.test, ast.Constant) and node.test.value is True:
                    raise MediaGenerationError(
                        "CODE_VALIDATION_FAILED", f"{specification.path} 包含恒真 assert True",
                        "code_test_strength",
                    )
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {
                    "assertTrue", "assertIsNone", "assertEqual",
                } and node.args:
                    first = node.args[0]
                    trivial = isinstance(first, ast.Constant) and first.value in {True, None}
                    same = len(node.args) > 1 and ast.dump(first) == ast.dump(node.args[1])
                    if trivial or same:
                        raise MediaGenerationError(
                            "CODE_VALIDATION_FAILED", f"{specification.path} 包含恒真或无意义断言",
                            "code_test_strength",
                        )
            return tests, assertions

        old_tests, old_assertions = metrics(before)
        new_tests, new_assertions = metrics(after)
        if new_tests < old_tests or new_assertions < old_assertions:
            raise MediaGenerationError(
                "CODE_VALIDATION_FAILED",
                f"{specification.path} 修复时删除测试或减少断言，拒绝降低验证标准",
                "code_test_strength",
            )

    def _plan(
        self, model: BaseGenerativeModel, requirement: str, min_lines: int, target_lines: int, with_tests: bool,
    ) -> dict[str, Any]:
        instruction = (
            f"为以下需求设计一个小而完整的 Python 项目：{requirement}\n"
            f"目标总行数约 {target_lines}，明确最低行数为 {min_lines}。"
            "只输出 JSON：{\"project_name\":\"...\",\"entrypoint\":\"main.py\",\"files\":["
            "{\"path\":\"...\",\"purpose\":\"...\",\"public_interfaces\":\"...\","
            "\"signatures\":{\"函数或类.方法\":\"完整参数、默认值和返回类型\"}}]}。"
            "每个 Python 文件必须给出 signatures，跨文件构造器、参数顺序、返回值和异常必须一致。"
            "按基础实现、CLI、测试、入口的依赖顺序排列文件；测试不能先于被测实现。"
            "文件必须覆盖实现、持久化、CLI 和错误处理，避免无意义的拆分。"
            "目标不超过 800 行时最多规划 6 个文件（含测试与入口），优先少而完整的文件。"
            + ("必须包含 tests/test_*.py 的真实 unittest 测试，覆盖核心操作和 CLI 参数到行为的映射，只调用计划中的接口，不发明属性、异常类或方法。" if with_tests else "按用户要求不生成测试。")
        )
        response = model.generate(GenerationRequest(
            prompt=instruction,
            system_prompt="你是资深 Python 架构师。只输出可执行的紧凑 JSON 项目计划，不生成代码或解释。",
            max_tokens=1400, temperature=0.1, seed=42,
            metadata={"purpose": "code_project_plan"},
        ))
        try:
            return self._parse_plan(response.text)
        except MediaGenerationError:
            repaired = model.generate(GenerationRequest(
                prompt=instruction + "\n上次输出不是完整 JSON。请只返回完整 JSON，不要 Markdown。",
                system_prompt="只返回完整合法 JSON 项目计划，禁止任何额外文字。",
                max_tokens=1400, temperature=0.0, seed=43,
                metadata={"purpose": "code_project_plan_repair"},
            ))
            return self._parse_plan(repaired.text)

    @staticmethod
    def _parse_plan(text: str) -> dict[str, Any]:
        try:
            start = text.find("{")
            if start < 0:
                raise ValueError("没有项目计划 JSON")
            payload, _ = json.JSONDecoder().raw_decode(text[start:])
            if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
                raise ValueError("项目计划缺少 files")
            return payload
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise MediaGenerationError("CODE_PLAN_INVALID", f"项目计划 JSON 无效：{exc}", "code_plan") from exc

    def _specifications(self, plan: dict[str, Any], with_tests: bool) -> list[CodeFileSpec]:
        if not 1 <= len(plan["files"]) <= self.max_files:
            raise MediaGenerationError("CODE_PLAN_INVALID", f"项目文件数必须位于 1 到 {self.max_files}", "code_plan")
        specifications = []
        seen = set()
        for raw in plan["files"]:
            if not isinstance(raw, dict):
                raise MediaGenerationError("CODE_PLAN_INVALID", "文件契约必须是对象", "code_plan")
            path = self._safe_path(raw.get("path", ""))
            if path in seen:
                raise MediaGenerationError("CODE_PLAN_INVALID", f"重复文件路径：{path}", "code_plan")
            seen.add(path)
            purpose = str(raw.get("purpose", "")).strip()
            if not purpose:
                raise MediaGenerationError("CODE_PLAN_INVALID", f"文件 {path} 缺少职责", "code_plan")
            signatures = raw.get("signatures", {})
            if not isinstance(signatures, dict) or any(
                not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", name)
                or not isinstance(signature, str) or not signature.strip()
                for name, signature in signatures.items()
            ):
                raise MediaGenerationError("CODE_PLAN_INVALID", f"文件 {path} 的 signatures 无效", "code_plan")
            specifications.append(CodeFileSpec(
                path, purpose, str(raw.get("public_interfaces", "")),
                entrypoint=path == str(plan.get("entrypoint", "main.py")),
                signatures=signatures,
            ))
        if with_tests and not any(item.path.startswith("tests/") and item.path.endswith(".py") for item in specifications):
            raise MediaGenerationError("CODE_PLAN_INVALID", "项目计划缺少 tests/test_*.py 单元测试文件", "code_plan")
        self._entrypoint(specifications)
        return specifications

    @staticmethod
    def _safe_path(value: Any) -> str:
        text = str(value).replace("\\", "/").strip()
        path = PurePosixPath(text)
        if not text or path.is_absolute() or ".." in path.parts or any(
            not re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in path.parts
        ):
            raise MediaGenerationError("CODE_PATH_INVALID", f"不安全的项目文件路径：{text}", "code_path")
        if path.suffix not in {".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml"}:
            raise MediaGenerationError("CODE_PATH_INVALID", f"不支持的项目文件格式：{text}", "code_path")
        return str(path)

    @staticmethod
    def _entrypoint(specifications: list[CodeFileSpec]) -> str:
        entrypoints = [item.path for item in specifications if item.entrypoint]
        if len(entrypoints) != 1:
            raise MediaGenerationError("CODE_PLAN_INVALID", "项目必须且只能指定一个存在的入口文件", "code_plan")
        if not entrypoints[0].endswith(".py"):
            raise MediaGenerationError("CODE_PLAN_INVALID", "Python 入口文件必须使用 .py 后缀", "code_plan")
        return entrypoints[0]

    def _generate_file(
        self, model: BaseGenerativeModel, requirement: str, plan: dict[str, Any], specification: CodeFileSpec,
        file_index: int, file_count: int, progress: Callable[[str], None] | None,
        dependency_context: str = "",
    ) -> tuple[str, int]:
        if specification.path.endswith("__init__.py") and not specification.signatures and specification.interfaces.strip().casefold() in {"", "无", "none", "package marker"}:
            return "", 0
        code = ""
        seen = set()
        file_target = min(240, max(45, math.ceil(int(plan.get("target_lines", 300)) / file_count)))
        for chunk_index in range(1, self.max_chunks_per_file + 1):
            if progress:
                progress(f"生成 {specification.path}（文件 {file_index}/{file_count}）第 {chunk_index} 段")
            response = model.generate(GenerationRequest(
                prompt=(
                    f"完整需求：{requirement}\n项目计划：{json.dumps(plan, ensure_ascii=False)}\n"
                    f"当前文件：{specification.path}\n职责：{specification.purpose}\n"
                    f"公共接口：{specification.interfaces}\n"
                    f"必须遵守的完整签名：{json.dumps(specification.signatures, ensure_ascii=False)}\n"
                    f"已实现的依赖源码（必须直接导入复用，不得重新定义其中的类）：\n{dependency_context or '当前文件没有已生成依赖'}\n"
                    f"本文件目标约 {file_target} 行；不为了凑行数重复代码、文档字符串或无意义注释。\n"
                    + (
                        "从零开始实现当前文件，优先用50到80行紧凑代码在一次输出中写完这个文件。"
                        if not code else
                        "只续写当前文件尚未实现的部分，每次不超过60行有用代码，不重复已有代码。"
                    )
                    + "若当前文件职责和公共接口已全部完成，末尾输出 <FILE_COMPLETE>；否则末尾输出 <CONTINUE>。\n"
                    f"已有代码尾部：\n{code[-3000:]}"
                ),
                system_prompt=(
                    "你是资深 Python 工程师。只输出当前文件的代码，不要 Markdown 围栏、解释或完成声明。"
                    "保持已有缩进与接口一致，处理异常和边界条件，不伪造未实现的功能。"
                    "只使用标准库。测试文件必须使用 unittest，并严格按其他文件的签名编写真实断言。"
                    "必须覆盖核心操作及 CLI 参数到行为的映射，不能仅测试入口能显示帮助。"
                    "不得重新定义依赖文件中的类或函数。argparse 默认已有 -h/--help，不要重复注册。"
                    "实现当前文件职责后就结束，不要扩写其他模块。"
                    + (
                        f"你正在编写入口 {specification.path}，必须实现 main() 和标准入口判断，"
                        "调用依赖提供的统一 run/main 接口；禁止复制 CLI 类、业务类或测试代码，不重复命令分发。"
                        if specification.entrypoint else ""
                    )
                ),
                max_tokens=self.chunk_tokens, temperature=0.1, seed=100 + file_index * 20 + chunk_index,
                metadata={"purpose": "code_project_chunk", "path": specification.path, "chunk": chunk_index},
            ))
            self._record_raw(specification.path, chunk_index, response.text)
            complete = "<FILE_COMPLETE>" in response.text
            fragment = self._code_fragment(response.text)
            normalized = re.sub(r"\s+", " ", fragment).strip()
            if not normalized:
                if not code:
                    raise MediaGenerationError(
                        "CODE_GENERATION_INCOMPLETE", f"{specification.path} 第 {chunk_index} 段没有有效代码", "code_chunk",
                    )
                break
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            if digest in seen:
                if progress:
                    progress(f"{specification.path} 出现重复续写，停止拼接并进行一次有界定稿")
                break
            seen.add(digest)
            code += ("\n" if code and not code.endswith("\n") else "") + fragment.strip("\n").rstrip() + "\n"
            if complete:
                return self._finish_file(model, specification, code, chunk_index, dependency_context)
            if (chunk_index == 1 or chunk_index % 2 == 0) and self._is_parseable(specification, code):
                if self._completion_check(model, specification, code, chunk_index):
                    return self._finish_file(model, specification, code, chunk_index, dependency_context)
        if progress:
            progress(f"{specification.path} 达到续写边界，进行一次紧凑完整定稿")
        return self._finalize_file(model, specification, code, self.max_chunks_per_file, seen, dependency_context)

    @staticmethod
    def _is_parseable(specification: CodeFileSpec, code: str) -> bool:
        try:
            CodeWriter._validate_file(specification, code)
            return True
        except MediaGenerationError:
            return False

    def _completion_check(
        self, model: BaseGenerativeModel, specification: CodeFileSpec, code: str, chunk: int,
    ) -> bool:
        response = model.generate(GenerationRequest(
            prompt=(
                f"检查文件 {specification.path} 是否已实现职责“{specification.purpose}”"
                f"和公共接口“{specification.interfaces}”，以及签名 {specification.signatures}。只依据已有代码，不补写代码。"
                "若这个文件已经完成，仅返回 <FILE_COMPLETE>；若仍缺少功能，仅返回 <CONTINUE>。\n"
                f"代码：\n{code[-7000:]}"
            ),
            system_prompt="你是严格的代码完成度检查器。只返回一个指定标记。",
            max_tokens=32, temperature=0.0, seed=700 + chunk,
            metadata={"purpose": "code_completion_check", "path": specification.path, "chunk": chunk},
        ))
        self._record_raw(specification.path, chunk, response.text, stage="completion")
        return response.text.strip() == "<FILE_COMPLETE>"

    def _finalize_file(
        self, model: BaseGenerativeModel, specification: CodeFileSpec, code: str,
        chunks: int, seen: set[str], dependency_context: str = "",
    ) -> tuple[str, int]:
        syntax_error = ""
        try:
            self._validate_file(specification, code)
        except MediaGenerationError as exc:
            syntax_error = str(exc)
        response = model.generate(GenerationRequest(
            prompt=(
                f"将文件 {specification.path} 定稿为一个紧凑、完整、可运行的文件。\n"
                f"职责：{specification.purpose}\n必须保留公共接口：{specification.interfaces}\n"
                f"必须保留完整签名：{specification.signatures}\n"
                f"已有草稿的校验问题：{syntax_error or '续写未正常结束；检查是否重复或遗漏功能'}\n"
                "可以简化草稿，但必须完整实现本文件职责，不得省略函数体、复制其他文件或依赖不存在的接口。"
                "只输出修正后的完整文件，不要 Markdown、解释或完成标记。最多约180行有用代码。\n"
                f"依赖源码（必须导入复用，不得重复定义）：\n{dependency_context}\n"
                f"已有草稿：\n{code[-12000:]}"
            ),
            system_prompt="你是资深 Python 定稿工程师。只输出当前文件的完整可解析代码。",
            max_tokens=min(4096, max(2048, self.chunk_tokens * 3)),
            temperature=0.0, seed=800 + chunks,
            metadata={"purpose": "code_finalize", "path": specification.path, "chunk": chunks},
        ))
        self._record_raw(specification.path, chunks, response.text, stage="finalize")
        finalized = self._code_fragment(response.text)
        normalized = re.sub(r"\s+", " ", finalized).strip()
        if not normalized or hashlib.sha256(normalized.encode("utf-8")).hexdigest() in seen:
            raise MediaGenerationError(
                "CODE_GENERATION_INCOMPLETE",
                f"{specification.path} 定稿没有产生新的有效实现；已保留原始输出",
                "code_finalize",
            )
        try:
            self._validate_file(specification, finalized)
        except MediaGenerationError as exc:
            if exc.code != "CODE_VALIDATION_FAILED":
                raise
            return self._repair_file(model, specification, finalized, chunks + 1, str(exc), dependency_context)
        return finalized + ("\n" if not finalized.endswith("\n") else ""), chunks + 1

    def _finish_file(
        self, model: BaseGenerativeModel, specification: CodeFileSpec, code: str, chunks: int,
        dependency_context: str = "",
    ) -> tuple[str, int]:
        try:
            self._validate_file(specification, code)
            return code, chunks
        except MediaGenerationError as exc:
            if exc.code != "CODE_VALIDATION_FAILED":
                raise
            if len(code) > 16_000:
                return self._finalize_file(model, specification, code, chunks, set(), dependency_context)
            return self._repair_file(model, specification, code, chunks, str(exc), dependency_context)

    def _repair_file(
        self, model: BaseGenerativeModel, specification: CodeFileSpec, code: str,
        chunks: int, error: str, dependency_context: str = "",
    ) -> tuple[str, int]:
        if len(code) > 16_000:
            raise MediaGenerationError(
                "CODE_GENERATION_INCOMPLETE", f"{specification.path} 过大且语法不完整，需要人工按段修复", "code_repair",
            )
        response = model.generate(GenerationRequest(
            prompt=(
                f"文件 {specification.path} 的完整性校验失败：{error}\n"
                f"职责：{specification.purpose}\n接口：{specification.interfaces}\n完整签名：{specification.signatures}\n"
                "请返回修正后的完整文件，保留已有可用实现与公共接口，不要输出解释或 Markdown。"
                "只使用标准库；测试必须使用 unittest。不得删除测试、降低断言标准或硬编码测试答案。"
                "实现文件应与调用方签名一致；测试文件应按真实契约修正错误调用，而不是为错误实现背书。"
                + (
                    "如果测试把数据库写入源码目录，必须用 tempfile.TemporaryDirectory 或 NamedTemporaryFile，"
                    "不能用 os.path.dirname(__file__) 作为测试写入位置，也不能修改验证器权限。"
                    if specification.path.startswith("tests/") else ""
                )
                + f"当前文件内容：\n{code}\n依赖源码：\n{dependency_context}"
            ),
            system_prompt=(
                "你是严格的 Python 代码审查与修复工程师。只输出可解析的完整代码文件。"
                "依赖已有类必须导入复用，不得重复定义；argparse 不得重复注册内置帮助参数。"
                + (
                    f"这是入口 {specification.path}，必须定义 main() 并调用依赖的统一 run/main，"
                    "禁止只返回 CLI 类、业务类或测试代码。"
                    if specification.entrypoint else ""
                )
            ),
            max_tokens=max(self.chunk_tokens, min(4096, max(2048, len(code) // 2))),
            temperature=0.0, seed=900 + chunks,
            metadata={"purpose": "code_repair", "path": specification.path},
        ))
        self._record_raw(specification.path, chunks, response.text, repair=True)
        repaired = self._code_fragment(response.text)
        self._validate_file(specification, repaired)
        return repaired + ("\n" if not repaired.endswith("\n") else ""), chunks + 1

    def _record_raw(self, path: str, chunk: int, content: str, repair: bool = False, stage: str = "") -> None:
        root = getattr(self, "_raw_task", None)
        if root is None:
            return
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", path)
        suffix = "_repair" if repair else f"_{stage}" if stage else ""
        (root / f"{name}_{chunk:02d}{suffix}.txt").write_text(content, encoding="utf-8")

    @staticmethod
    def _code_fragment(text: str) -> str:
        fragment = text.strip("\n").rstrip()
        fragment = re.sub(r"^```[A-Za-z0-9_-]*\s*\n", "", fragment)
        fragment = fragment.split("<FILE_COMPLETE>", 1)[0]
        fragment = fragment.replace("<CONTINUE>", "")
        fragment = re.sub(r"\n?```\s*$", "", fragment)
        return fragment.strip("\n").rstrip()

    @staticmethod
    def _validate_file(specification: CodeFileSpec, code: str) -> None:
        if specification.path.endswith(".py"):
            try:
                ast.parse(code, filename=specification.path)
            except SyntaxError as exc:
                raise MediaGenerationError(
                    "CODE_VALIDATION_FAILED", f"{specification.path} 的 Python 语法不完整：{exc}", "code_syntax",
                ) from exc
            if specification.path.startswith("tests/") and PurePosixPath(specification.path).name.startswith("test_") and not re.search(r"def\s+test_\w+", code):
                raise MediaGenerationError(
                    "CODE_VALIDATION_FAILED", f"{specification.path} 没有真实 test_* 测试函数", "code_tests",
                )
            missing = CodeWriter._missing_interfaces(specification.interfaces, ast.parse(code), specification.signatures)
            if missing:
                raise MediaGenerationError(
                    "CODE_VALIDATION_FAILED",
                    f"{specification.path} 缺少计划声明的公共接口：{', '.join(missing)}", "code_interfaces",
                )
        elif specification.path.endswith(".json"):
            try:
                json.loads(code)
            except json.JSONDecodeError as exc:
                raise MediaGenerationError("CODE_VALIDATION_FAILED", f"{specification.path} 的 JSON 无效：{exc}", "code_syntax") from exc

    @staticmethod
    def _missing_interfaces(description: str, tree: ast.AST, signatures: dict[str, str] | None = None) -> list[str]:
        required = set(re.findall(r"\b[a-zA-Z_]\w*_[a-zA-Z0-9_]+\b", description))
        required.update(re.findall(r"\b([A-Z][A-Za-z0-9_]+)\s+class\b", description))
        required.update(re.findall(r"\b([A-Za-z_]\w*)\s*\(\s*\)", description))
        required.update(re.findall(r"\b([a-z_]\w*)\s+(?:function|method)\b", description))
        for match in re.finditer(
            r"((?:[A-Za-z_]\w*\s*[,/]\s*)+[A-Za-z_]\w*)\s+(?:functions?|methods?)\b", description,
        ):
            required.update(re.split(r"\s*[,/]\s*", match.group(1)))
        for group in re.findall(r"\b[A-Za-z_]\w*(?:/[A-Za-z_]\w*)+\b", description):
            required.update(group.split("/"))
        for name in signatures or {}:
            required.update(name.split("."))
        defined = {
            node.name for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                defined.update(target.id for target in targets if isinstance(target, ast.Name))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                defined.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        return sorted(required - defined)

    @staticmethod
    def _meaningful_lines(code: str) -> int:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return 0
        docstring_lines: set[int] = set()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) or not node.body:
                continue
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docstring_lines.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
        return sum(
            bool(line.strip()) and not line.lstrip().startswith("#") and index not in docstring_lines
            for index, line in enumerate(code.splitlines(), 1)
        )

    @staticmethod
    def _save_manifest(
        path: Path, plan: dict[str, Any], records: list[dict[str, Any]], status: str,
        target_lines: int, validation: dict[str, Any] | None = None,
    ) -> None:
        path.write_text(json.dumps({
            "status": status, "plan": plan, "files": records, "target_lines": target_lines,
            "total_lines": sum(record["lines"] for record in records),
            "meaningful_lines": sum(record.get("meaningful_lines", 0) for record in records),
            "validation": validation or {"execution": "not_run"},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
