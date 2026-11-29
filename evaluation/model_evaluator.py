from __future__ import annotations

import json
from typing import Any

from agent.types import TaskResult
from models.generative import BaseGenerativeModel, GenerationRequest
from models.router import extract_json_object


class ModelResultEvaluator:
    def __init__(self, model: BaseGenerativeModel, seed: int = 42) -> None:
        self.model = model
        self.seed = seed

    def review(self, user_input: str, result: TaskResult, deadline: float | None = None) -> dict[str, Any] | None:
        attempts = [attempt for step in result.steps for attempt in step.attempts]
        if not attempts:
            return None
        try:
            steps = [
                {
                    "step_id": step.step_id, "tool": step.tool_name,
                    "arguments": step.arguments, "status": step.status.value,
                    "results": [attempt.to_dict() for attempt in step.attempts],
                }
                for step in result.steps
            ]
            response = self.model.generate(GenerationRequest(
                prompt=(
                    f"用户要求：{user_input}\n确定性执行状态：{result.status.value}\n"
                    f"步骤与工具真实返回：{json.dumps(steps, ensure_ascii=False)[:7000]}\n"
                    "复核工具结果是否回应用户，综合为简洁中文回答。只能使用工具返回的信息，"
                    "不要声称执行了未执行的操作。输出 {\"verdict\":\"success|review|failed\","
                    "\"confidence\":0.0,\"summary\":\"最终回答\",\"issues\":[]}"
                ),
                system_prompt=(
                    "你是EvoMind的结果复核器。工具真实返回优先于你的先验知识，不得修改计算结果或补造事实。"
                    "对生成的图像、音频和视频只能报告文件已生成、路径和探测信息，不得声称已观看、收听或验证内容符合提示。"
                    "只有 streams 中实际存在 audio 流时才能说存在音轨；不得根据用户提示臆造背景音乐或旁白。"
                ),
                max_tokens=450, temperature=0.05, seed=self.seed,
                metadata={"task_id": result.task_id, "purpose": "model_result_evaluation", "deadline": deadline},
            ))
            payload = extract_json_object(response.text)
            verdict = str(payload.get("verdict", "review"))
            if verdict not in {"success", "review", "failed"}:
                raise ValueError("无效复核结论")
            summary = str(payload.get("summary", "")).strip()
            if not summary:
                raise ValueError("复核总结为空")
            issues = payload.get("issues", [])
            return {
                "verdict": verdict,
                "confidence": max(0.0, min(float(payload.get("confidence", 0.0)), 1.0)),
                "summary": summary, "issues": issues if isinstance(issues, list) else [str(issues)],
                "deterministic_status": result.status.value,
                "authority": "模型综合结果文本；确定性状态与工具安全结论不被覆盖",
            }
        except Exception as exc:
            return {
                "verdict": "review", "confidence": 0.0,
                "summary": "", "issues": [f"模型结果复核失败：{type(exc).__name__}: {exc}"],
                "deterministic_status": result.status.value,
                "authority": "复核失败，保留原始工具结果",
            }
