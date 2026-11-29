from __future__ import annotations

import json
from typing import Any

from models.base import ModelRequest, ModelResponse
from models.generative import BaseGenerativeModel, GenerationRequest


def extract_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError("输出中没有 JSON 对象")
    payload, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(payload, dict):
        raise ValueError("模型输出必须是 JSON 对象")
    return payload


def structured_local_prediction(
    model: BaseGenerativeModel, request: ModelRequest, max_tokens: int, seed: int
) -> ModelResponse:
    tools = request.parameters.get("available_tools", [])
    generated = model.generate(GenerationRequest(
        prompt=(
            f"用户输入：{request.text}\n可用工具：{', '.join(tools)}\n"
            "如果需要工具，intent 必须是 tool:工具名，tool_arguments 是参数对象。"
            "普通对话用 dialogue；无法确定用 unknown。只输出一个 JSON 对象，不要 Markdown。"
        ),
        system_prompt=(
            "你是EvoMind的本地任务路由器。你只能声明工具调用，不能声称工具已经执行。"
            "输出 schema：{\"intent\":\"dialogue|unknown|tool:name\","
            "\"response\":\"对话文本\",\"tool_arguments\":{},\"confidence\":0.0}。"
        ),
        max_tokens=min(max_tokens, 384), temperature=0.1, seed=seed,
    ))
    try:
        payload = extract_json_object(generated.text)
        intent = str(payload.get("intent", "unknown"))
        if intent not in {"dialogue", "unknown"} and not intent.startswith("tool:"):
            raise ValueError("无效 intent")
        confidence = max(0.0, min(float(payload.get("confidence", 0.5)), 1.0))
        parameters = payload.get("tool_arguments", {})
        if not isinstance(parameters, dict):
            raise ValueError("tool_arguments 必须是对象")
        if intent == "dialogue":
            parameters = {"response": str(payload.get("response", "")), "supported": True}
        return ModelResponse(
            intent=intent, confidence=confidence, parameters=parameters,
            source_text=request.text, reasoning=f"{model.architecture} 结构化预测",
            unsupported_reason=str(payload.get("response", "")) if intent == "unknown" else None,
        )
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return ModelResponse(
            "unknown", 0.0, source_text=request.text,
            reasoning="本地模型未产生有效结构化路由",
            unsupported_reason=f"结构化输出解析失败：{exc}",
        )
