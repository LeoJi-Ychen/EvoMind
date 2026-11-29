from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agent.core import LocalAgent
from configs.settings import AgentConfig
from interfaces.cli import CLI


PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EvoMind V4.0 — 本地多脑智能体")
    parser.add_argument("command", nargs="*", help="可选的单次指令，例如：计算 2+3")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.json"), help="本地 JSON 配置路径")
    parser.add_argument("--once", "-c", dest="once", help="执行一条指令后退出")
    parser.add_argument("--yes", "-y", action="store_true", help="确认本次进程内的覆盖/删除操作")
    parser.add_argument("--debug", action="store_true", help="开启详细步骤日志")
    parser.add_argument("--model", help="使用已注册模型，例如 qwen3_5_9b、qwen3_8b、local_gguf")
    parser.add_argument("--model-path", help="本地 GGUF 文件或 Transformers 模型目录")
    parser.add_argument("--adapter-path", help="可选本地 LoRA 适配器目录")
    parser.add_argument("--benchmark-context", action="store_true", help="实测 4K/8K/16K 上下文性能并保存选择")
    parser.add_argument("--version", action="version", version="EvoMind V4.0")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    config_path = Path(args.config)
    config = AgentConfig.load(config_path, PROJECT_ROOT)
    if args.debug:
        config.values["debug"] = True
    if args.model:
        config.values["model_type"] = args.model
    if args.model_path:
        selected_model = config.values["model_type"]
        if selected_model == "local_transformers":
            config.values["hf_model_path"] = args.model_path
        elif selected_model in {"local_llama_server", "qwen3_5_9b", "qwen3_8b"}:
            key = {
                "local_llama_server": "server_model_path",
                "qwen3_5_9b": "candidate_server_model_path",
                "qwen3_8b": "fallback_server_model_path",
            }[selected_model]
            config.values[key] = args.model_path
        else:
            config.values["local_model_path"] = args.model_path
    if args.adapter_path:
        config.values["hf_adapter_path"] = args.adapter_path
    try:
        print("正在初始化 EvoMind；主模型将按需加载……", flush=True)
        agent = LocalAgent(config)
    except Exception as exc:
        print(f"Agent 启动失败：{exc}", file=sys.stderr)
        return 2
    try:
        if args.benchmark_context:
            print(agent.benchmark_context())
            return 0
        cli = CLI(agent, assume_yes=args.yes)
        command = args.once if args.once is not None else " ".join(args.command).strip()
        if command:
            return cli.run_once(command)
        return cli.start()
    finally:
        agent.close()


if __name__ == "__main__":
    raise SystemExit(main())
