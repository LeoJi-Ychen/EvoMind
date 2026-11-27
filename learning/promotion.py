from __future__ import annotations

from pathlib import Path
from typing import Any


class CandidatePromotionPolicy:
    @staticmethod
    def evaluate(
        report: dict[str, Any], current_architecture: str, training_model_path: Path,
        hf_model_path: Path, auto_promote: bool,
    ) -> dict[str, Any]:
        reasons: list[str] = []
        eligible = True
        if not report.get("independent_evaluation"):
            eligible = False
            reasons.append("没有独立留出评估，只能作为冒烟候选")
        if report.get("status") != "candidate_pending_approval":
            eligible = False
            reasons.append("训练报告未进入待晋级状态")
        if report.get("candidate_loss", float("inf")) >= report.get("baseline_loss", float("inf")):
            eligible = False
            reasons.append("候选独立评估损失未改善")
        if current_architecture != "local_transformers":
            eligible = False
            reasons.append("当前 GGUF 运行时不能直接加载 HF LoRA，禁止以降级替换冒充升级")
        if training_model_path.resolve() != hf_model_path.resolve():
            eligible = False
            reasons.append("训练基础模型与当前 HF 推理基础模型不一致")
        if not auto_promote:
            reasons.append("自动晋级未启用；候选保持隔离")
        return {
            "eligible": eligible and auto_promote,
            "candidate_directory": report.get("output_directory"),
            "current_architecture": current_architecture,
            "reasons": reasons or ["独立评估改善且运行时兼容"],
            "action": "pending_activation" if eligible and auto_promote else "keep_candidate_isolated",
        }
