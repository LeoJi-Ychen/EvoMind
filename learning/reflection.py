from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.types import TaskResult, TaskStatus


@dataclass(slots=True)
class FailureReport:
    category: str
    hypotheses: list[str]
    evidence: list[str]
    iteration_level: str
    action: str
    validation: str
    uncertainty: str = "归因需要由重执行或独立实验验证"

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category, "hypotheses": self.hypotheses,
            "evidence": self.evidence, "iteration_level": self.iteration_level,
            "action": self.action, "validation": self.validation,
            "uncertainty": self.uncertainty,
        }


class FailureDiagnoser:
    def diagnose(self, result: TaskResult) -> FailureReport:
        evidence = [step.error or attempt.error or "" for step in result.steps for attempt in step.attempts]
        text = " ".join([result.error or "", *evidence]).casefold()
        if any(token in text for token in ("audio_synthesis", "music_generation_unavailable", "native_video_unavailable")):
            return FailureReport(
                "media_capability", ["本地媒体后端、有效采样或模型权重不满足生成条件"],
                evidence, "L3", "检查文本与本地后端；不重复调用已确认不可用的能力",
                "检查有效采样、模型完整性和明确的本地降级结果",
            )
        if any(attempt.code == "MEDIA_SUBJECT_MISMATCH" for step in result.steps for attempt in step.attempts):
            return FailureReport(
                "media_capability", ["末帧主体复核存在明确不一致，需保留片段和原始视觉证据"],
                evidence, "L3", "保留分场与复核文本，不重复整个媒体任务",
                "检查真实末帧与视觉判断；不把冲突描述伪装成确定性失败",
            )
        if any(attempt.code == "EXECUTION_ERROR" for step in result.steps for attempt in step.attempts):
            return FailureReport(
                "local_execution", ["本地工具、模型服务或资源发生未分类异常；需先检查直接异常"],
                evidence, "L1", "保留原始错误，不在原因未明时重跑整个任务",
                "根据本地日志修复后重新执行原任务，不降低验收标准",
            )
        if "code_" in text or "代码不完整" in text:
            return FailureReport(
                "code_validation_or_generation", ["代码生成、断点或实际运行验证未通过"],
                evidence, "L4", "保留部分代码、原始输出与测试日志；从匹配的断点恢复或调整契约后重新验证",
                "检查实际文件、运行日志与公共接口；不通过重复整项生成或弱化测试掩盖失败",
            )
        if any(token in text for token in ("参数", "argument", "expression", "schema", "缺少必要")):
            return FailureReport("invalid_arguments", ["模型输出参数不完整或格式不兼容"], evidence, "L0", "校验参数并采用更严格输出约束后重试", "原始任务参数校验与真实工具返回")
        if any(token in text for token in ("network", "网络", "dns", "timeout", "连接")):
            return FailureReport("network_unavailable", ["网络、DNS或外部服务不可用"], evidence, "L1", "切换本地知识/模型后重试", "不得把外部服务失败误报为模型推理失败")
        if any(token in text for token in ("权限", "path", "目录", "授权")):
            return FailureReport("permission_or_safety", ["路径或操作超出安全边界"], evidence, "L0", "拒绝越权并请求用户明确授权", "安全规则不能被重试绕过")
        if any(token in text for token in ("显存", "内存", "资源", "memory", "oom")):
            return FailureReport("resource_exhaustion", ["上下文、显存或CPU内存不足"], evidence, "L5", "缩小热上下文、分块或降低GPU层数", "比较资源消耗和实际成功率")
        if any(token in text for token in ("工具", "tool", "不存在", "disabled")):
            return FailureReport("module_selection", ["工具不存在、被禁用或模块能力不匹配"], evidence, "L3", "选择已注册能力或报告能力缺口", "检查模块注册与真实能力")
        return FailureReport("planning_or_model", ["语义规划、模型输出或外部信息可能不准确"], evidence, "L1", "回退到更严格规划并重试", "比较重试前后真实状态，不直接相信模型自评")


@dataclass(slots=True)
class IterationRecord:
    before_status: str
    after_status: str | None
    report: dict[str, Any]
    improved: bool
    external_help_recommended: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "before_status": self.before_status, "after_status": self.after_status,
            "report": self.report, "improved": self.improved,
            "external_help_recommended": self.external_help_recommended,
            "metadata": self.metadata,
        }


class IterationEngine:
    def __init__(self, max_attempts: int = 1) -> None:
        self.max_attempts = max(0, min(max_attempts, 1))

    def improve(self, agent: Any, result: TaskResult) -> IterationRecord:
        report = FailureDiagnoser().diagnose(result)
        if report.category in {"permission_or_safety", "invalid_arguments", "code_validation_or_generation", "media_capability", "local_execution"}:
            return IterationRecord(result.status.value, None, report.to_dict(), False, False)
        if self.max_attempts <= 0:
            return IterationRecord(result.status.value, None, report.to_dict(), False, True)
        retry_result = None
        if report.category in {"network_unavailable", "planning_or_model"}:
            original = agent.config.values["model_planning_enabled"]
            network = getattr(agent, "web_client", None)
            network_state = getattr(network, "enabled", None)
            researcher = getattr(agent, "auto_researcher", None)
            research_state = getattr(researcher, "enabled", None)
            try:
                agent.config.values["model_planning_enabled"] = False
                if report.category == "network_unavailable":
                    if network is not None:
                        network.enabled = False
                    if researcher is not None:
                        researcher.enabled = False
                retry_result = agent.run(result.user_input, _allow_reflection=False)
            finally:
                agent.config.values["model_planning_enabled"] = original
                if network_state is not None:
                    network.enabled = network_state
                if research_state is not None:
                    researcher.enabled = research_state
        if retry_result and retry_result.status == TaskStatus.SUCCESS:
            return IterationRecord(result.status.value, retry_result.status.value, report.to_dict(), True, False, {
                "retry_task_id": retry_result.task_id, "retry_output": retry_result.output,
                "validation": "重执行任务的确定性状态为 success；不代表神经网络权重已更新",
            })
        return IterationRecord(result.status.value, retry_result.status.value if retry_result else None, report.to_dict(), False, True)
