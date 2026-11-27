from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agent.utils import local_timestamp


@dataclass(slots=True)
class WeightTrainingConfig:
    base_model_path: Path
    samples_path: Path
    output_directory: Path
    max_length: int = 128
    learning_rate: float = 1e-4
    epochs: int = 1
    max_steps: int = 1
    lora_rank: int = 4
    lora_alpha: int = 8
    lora_dropout: float = 0.0


class LoRAWeightTrainer:
    def __init__(self, config: WeightTrainingConfig) -> None:
        self.config = config

    def train(self) -> dict[str, Any]:
        self._validate()
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        examples = self._load_examples()
        independent_evaluation = len(examples) >= 5
        evaluation_examples = examples[-1:] if independent_evaluation else examples
        training_examples = examples[:-1] if independent_evaluation else examples
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model_path, local_files_only=True, trust_remote_code=False
        )
        model_config = AutoConfig.from_pretrained(
            self.config.base_model_path, local_files_only=True, trust_remote_code=False
        )
        if not getattr(model_config, "use_sliding_window", False):
            model_config.sliding_window = None
        model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model_path, config=model_config,
            local_files_only=True, trust_remote_code=False,
            torch_dtype=dtype, attn_implementation="eager",
        ).to(device)
        model.config.use_cache = False
        baseline_loss = self._evaluate(model, tokenizer, evaluation_examples, device)
        lora = LoraConfig(
            r=self.config.lora_rank, lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj"],
        )
        model = get_peft_model(model, lora)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise RuntimeError("LoRA 未产生可训练参数")
        before = self._parameter_norm(trainable)
        optimizer = torch.optim.AdamW(trainable, lr=self.config.learning_rate)
        model.train()
        steps = 0
        losses: list[float] = []
        for _ in range(self.config.epochs):
            for example in training_examples:
                batch = self._encode(tokenizer, example, device)
                optimizer.zero_grad(set_to_none=True)
                output = model(**batch)
                loss = output.loss
                if loss is None or not torch.isfinite(loss):
                    raise RuntimeError("训练损失无效")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
                steps += 1
                if steps >= self.config.max_steps:
                    break
            if steps >= self.config.max_steps:
                break
        after = self._parameter_norm(trainable)
        candidate_loss = self._evaluate(model, tokenizer, evaluation_examples, device)
        changed = not math.isclose(before, after, rel_tol=1e-12, abs_tol=1e-12)
        if not changed:
            raise RuntimeError("训练后 LoRA 参数范数没有变化")
        output = self.config.output_directory
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"训练输出目录非空，拒绝覆盖：{output}")
        output.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output, safe_serialization=True)
        tokenizer.save_pretrained(output)
        if independent_evaluation:
            status = "candidate_pending_approval" if candidate_loss < baseline_loss else "rejected_not_improved"
        else:
            status = "candidate_smoke_only"
        report = {
            "created_at": local_timestamp(), "status": status,
            "base_model_path": str(self.config.base_model_path), "output_directory": str(output),
            "device": device, "steps": steps, "sample_count": len(examples),
            "independent_evaluation": independent_evaluation,
            "baseline_loss": baseline_loss, "candidate_loss": candidate_loss,
            "training_losses": losses, "trainable_parameter_count": sum(p.numel() for p in trainable),
            "parameter_norm_before": before, "parameter_norm_after": after,
            "parameters_changed": changed, "config": self._safe_config(),
            "notice": "候选适配器未替换正式模型；冒烟训练或损失下降不等于通用能力提升。",
        }
        (output / "training_run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if device == "cuda":
            torch.cuda.empty_cache()
        return report

    def _validate(self) -> None:
        if not (self.config.base_model_path / "config.json").is_file():
            raise FileNotFoundError("训练基础模型不存在或不完整")
        if not self.config.samples_path.is_file():
            raise FileNotFoundError("训练样本文件不存在")
        if self.config.max_steps <= 0 or self.config.max_length < 16:
            raise ValueError("训练步数必须为正，最大长度至少为 16")
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            import peft  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("缺少 PyTorch、Transformers 或 PEFT 本地训练依赖") from exc

    def _load_examples(self) -> list[dict[str, str]]:
        examples: list[dict[str, str]] = []
        for line in self.config.samples_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            output = item.get("expected_output")
            if not output and item.get("rating") in {4, 5}:
                output = item.get("predicted_output")
            if item.get("input_text") and output:
                examples.append({"input": str(item["input_text"]), "output": str(output)})
        if not examples:
            raise ValueError("没有用户纠正或高评分样本可用于训练")
        return examples[:128]

    def _encode(self, tokenizer, example: dict[str, str], device: str) -> dict[str, Any]:
        import torch
        messages = [{"role": "user", "content": example["input"]}]
        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = "用户：" + example["input"] + "\n助手："
        answer = example["output"] + (tokenizer.eos_token or "")
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        ids = (prompt_ids + answer_ids)[: self.config.max_length]
        labels = ([-100] * len(prompt_ids) + answer_ids)[: self.config.max_length]
        if not any(label != -100 for label in labels):
            raise ValueError("样本过长，回答部分被截断")
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": torch.tensor([labels], dtype=torch.long, device=device),
        }

    def _evaluate(self, model, tokenizer, examples: list[dict[str, str]], device: str) -> float:
        import torch
        model.eval()
        losses = []
        with torch.inference_mode():
            for example in examples:
                loss = model(**self._encode(tokenizer, example, device)).loss
                losses.append(float(loss.detach().cpu()))
        model.train()
        return sum(losses) / len(losses)

    @staticmethod
    def _parameter_norm(parameters) -> float:
        import torch
        return math.sqrt(sum(float(parameter.detach().float().pow(2).sum().cpu()) for parameter in parameters))

    def _safe_config(self) -> dict[str, Any]:
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(self.config).items()
        }
