from __future__ import annotations

import torch
from diffusers import FlowMatchEulerDiscreteScheduler


class LTXDistilledScheduler(FlowMatchEulerDiscreteScheduler):
    """使用检查点声明的固定轨迹，不接受管线自动生成的采样时间步。"""

    TIMESTEPS = (1.0, 0.9937, 0.9875, 0.9812, 0.9750, 0.9094, 0.7250, 0.4219)

    def set_timesteps(
        self, num_inference_steps: int | None = None, device=None,
        timesteps: list[float] | None = None, sigmas=None, mu=None,
    ) -> None:
        schedule = tuple(timesteps or self.TIMESTEPS)
        if schedule != self.TIMESTEPS:
            raise ValueError("LTX 0.9.8 蒸馏后端要求使用检查点声明的 8 个时间步")
        self.num_inference_steps = len(schedule)
        sigma_values = torch.tensor(schedule, dtype=torch.float32, device=device)
        self.timesteps = sigma_values * self.config.num_train_timesteps
        self.sigmas = torch.cat([sigma_values, torch.zeros(1, device=device)])
        self._step_index = None
        self._begin_index = None
