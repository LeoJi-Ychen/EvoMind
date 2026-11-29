from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from agent.utils import local_timestamp
from models.generative import BaseGenerativeModel, GenerationRequest


class ContextBenchmark:
    def __init__(self, model: BaseGenerativeModel, vram_limit_mb: int = 7400) -> None:
        self.model = model
        self.vram_limit_mb = vram_limit_mb

    def run(self, context_sizes: list[int]) -> dict[str, Any]:
        measurements = []
        for size in context_sizes:
            load_started = time.perf_counter()
            self.model.load()
            load_seconds = time.perf_counter() - load_started
            generation_started = time.perf_counter()
            response = self.model.generate(GenerationRequest(
                "请用一句中文回答什么是本地推理", system_prompt="你是EvoMind，回答简洁。",
                max_tokens=16, temperature=0.0, seed=42,
                metadata={"purpose": "context_performance_benchmark"},
            ))
            generation_seconds = time.perf_counter() - generation_started
            elapsed = time.perf_counter() - load_started
            tokens = response.completion_tokens or 0
            measurement = {
                "context_size": size, "elapsed_seconds": round(elapsed, 3),
                "load_seconds": round(load_seconds, 3),
                "generation_seconds": round(generation_seconds, 3),
                "completion_tokens": tokens,
                "tokens_per_second": round(tokens / generation_seconds, 3) if generation_seconds > 0 else 0.0,
                "vram_used_mb": self._vram_used_mb(),
                "passed": elapsed > 0 and bool(response.text.strip()),
            }
            self.model.unload()
            measurements.append(measurement)
        eligible = [
            item for item in measurements
            if item["passed"] and item["tokens_per_second"] >= 3.0
            and (item["vram_used_mb"] is None or item["vram_used_mb"] <= self.vram_limit_mb)
        ]
        selected = max(eligible, key=lambda item: item["context_size"]) if eligible else min(
            measurements, key=lambda item: item["context_size"]
        )
        return {
            "created_at": local_timestamp(), "measurements": measurements,
            "selected_context_size": selected["context_size"],
            "vram_limit_mb": self.vram_limit_mb,
            "selection_policy": "选择通过生成与显存约束的最大上下文；不满足时选择最小值",
        }

    @staticmethod
    def _vram_used_mb() -> int | None:
        try:
            completed = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if completed.returncode == 0:
                value = int(completed.stdout.strip().splitlines()[0])
                return value if value > 0 else None
        except (OSError, ValueError):
            pass
        return None
