from __future__ import annotations

import shlex
from typing import Sequence

from agent.core import LocalAgent
from agent.types import StepRecord, TaskResult, TaskStatus
from decision.decision import DecisionMaker
from interfaces.base import InteractionInterface
from interfaces.progress import ProgressMonitor


class CLI(InteractionInterface):
    def __init__(self, agent: LocalAgent, assume_yes: bool = False) -> None:
        self.agent = agent
        self.assume_yes = assume_yes
        self._running = False
        self.agent.confirmation_handler = self._confirm

    def start(self) -> int:
        self._running = True
        network = "显式联网已启用" if self.agent.config.values["network_enabled"] else "完全离线"
        engine = "本地生成模型与多脑" if self.agent.ensemble else "本地规则与并行分析"
        print(f"{self.agent.config.values['agent_name']} 已启动（{engine}，{network}）")
        device = self.agent.model.status().get("device_info")
        if device:
            print(f"本地推理设备：{device}")
        print("输入“帮助”查看指令，/quit 退出，任务运行时按 Ctrl+C 请求停止。")
        for warning in self.agent.config.warnings:
            print(f"配置警告：{warning}")
        while self._running:
            try:
                line = input("\nYou> ").strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                self.agent.cancel()
                print("\n已请求停止；当前没有运行中的任务。输入 /quit 退出。")
                continue
            if not line:
                continue
            if line.startswith("/"):
                try:
                    if self._handle_command(line):
                        continue
                    break
                except Exception as exc:
                    print(f"命令错误：{exc}")
                    continue
            try:
                result = self._run_task(line)
                self.print_result(result)
            except KeyboardInterrupt:
                self.agent.cancel()
                print("\n任务已取消。")
        self.stop()
        return 0

    def stop(self) -> None:
        self._running = False
        self.agent.cancel()

    def run_once(self, text: str) -> int:
        for warning in self.agent.config.warnings:
            print(f"配置警告：{warning}")
        result = self._run_task(text)
        self.print_result(result)
        if result.status == TaskStatus.CANCELLED:
            return 130
        return 0 if result.status == TaskStatus.SUCCESS else 1

    def _run_task(self, text: str) -> TaskResult:
        monitor = ProgressMonitor(self.agent.config.values["progress_interval_seconds"]) if self.agent.config.values["progress_enabled"] else None
        if monitor:
            monitor.start("当前任务", text)
        try:
            result = self.agent.run(
                text, self._on_step if self.agent.config.values["debug"] else None, monitor,
            )
        except BaseException:
            if monitor:
                monitor.stop("已中断")
            raise
        if monitor:
            monitor.stop(result.status.value)
        return result

    def print_result(self, result: TaskResult) -> None:
        print(f"[{result.status.value}] 任务 {result.task_id}")
        if self.agent.config.values["debug"] and result.metadata.get("reasoning"):
            reasoning = result.metadata["reasoning"]
            print(f"  并行模块：{', '.join(reasoning['modules'])}；耗时 {reasoning['elapsed_ms']}ms")
            for warning in reasoning["warnings"]:
                print(f"  模块警告：{warning}")
            if result.metadata.get("fast_path"):
                route = result.metadata["fast_path"]
                print(f"  快速路由：{route['backend']}；{route['reason'][:160]}")
            if result.metadata.get("watchdog"):
                watchdog = result.metadata["watchdog"]
                print(f"  前向监控：{watchdog['heartbeat_count']} 次进展；停滞={watchdog['stalled']}；恢复={watchdog['recovery_count']}")
            if result.metadata.get("semantic_analysis"):
                semantic = result.metadata["semantic_analysis"]
                print(f"  语义预处理：{semantic['primary_intent']}；置信度={semantic['confidence']}；应用={semantic['applied']}")
                if semantic["resolved_references"]:
                    print(f"  指代解析：{semantic['resolved_references']}")
            if result.metadata.get("model_plan"):
                plan = result.metadata["model_plan"]
                print(f"  模型规划：{plan['mode']}；应用={plan['applied']}；步骤={len(plan['steps'])}")
                for warning in plan["warnings"]:
                    print(f"  规划回退：{warning}")
            if result.metadata.get("model_evaluation"):
                evaluation = result.metadata["model_evaluation"]
                print(f"  模型复核：{evaluation['verdict']}；置信度={evaluation['confidence']}")
            if result.metadata.get("iteration"):
                iteration = result.metadata["iteration"]
                print(f"  失败诊断：{iteration['report']['category']}；改进={iteration['improved']}")
                print(f"  迭代等级：{iteration['report']['iteration_level']}；验证：{iteration['report']['validation']}")
            if result.metadata.get("ensemble"):
                ensemble = result.metadata["ensemble"]
                scores = ", ".join(f"{item['brain']}={item['score']}" for item in ensemble["candidates"])
                print(f"  多脑评分：{scores}；采用={ensemble['selected_brain']}；融合={ensemble['fusion_applied']}")
        print(result.output or "无输出")

    def _confirm(self, message: str) -> bool:
        if self.assume_yes:
            return True
        try:
            return input(f"{message} [y/N] ").strip().casefold() in {"y", "yes", "是", "确认"}
        except (EOFError, KeyboardInterrupt):
            return False

    def _on_step(self, step: StepRecord) -> None:
        print(f"  调试：{step.step_id} {step.tool_name or 'response'} -> {step.status.value}；调用次数={len(step.attempts)}")

    def _handle_command(self, line: str) -> bool:
        parts = shlex.split(line, posix=True)
        command = parts[0].casefold()
        if command in {"/quit", "/exit", "/q"}:
            return False
        if command == "/help":
            print(DecisionMaker.help_text())
            return True
        if command == "/clear":
            self.agent.clear_session()
            print("当前会话短期记忆已清空；长期记忆未改变。")
            return True
        if command == "/history":
            limit = int(parts[1]) if len(parts) > 1 else 10
            items = self.agent.experience.history(limit)
            print("\n".join(f"{item['created_at']} [{item['status']}] {item['task_id']}：{item['user_input']}" for item in items) or "暂无历史任务")
            return True
        if command == "/memory":
            query = line.partition(" ")[2]
            items = self.agent.long_term.search(query=query)
            print("\n".join(f"[{item['id']}] {item['content']} ({item['category']})" for item in items) or "未找到匹配的长期记忆")
            return True
        if command == "/debug":
            enabled = len(parts) > 1 and parts[1].casefold() in {"on", "true", "1", "开"}
            self.agent.set_debug(enabled)
            print(f"调试模式：{'开启' if enabled else '关闭'}")
            return True
        if command == "/stop":
            self.agent.cancel()
            print("已发送停止请求；交互模式任务运行时也可按 Ctrl+C。")
            return True
        if command == "/feedback":
            if len(parts) < 3:
                raise ValueError("用法：/feedback 任务ID 评分[1-5] [评论]")
            comment = " ".join(parts[3:])
            saved = self.agent.feedback(parts[1], int(parts[2]), comment)
            print(f"反馈已保存，训练样本 ID：{saved['sample_id']}（未执行模型训练）")
            return True
        if command == "/correct":
            if len(parts) < 3:
                raise ValueError("用法：/correct 任务ID 正确结果")
            saved = self.agent.correct(parts[1], line.split(None, 2)[2])
            print(f"纠正样本已保存，训练样本 ID：{saved['sample_id']}（未执行模型训练）")
            return True
        if command == "/conversation":
            limit = int(parts[1]) if len(parts) > 1 else 20
            events = self.agent.conversation.recent(limit)
            print("\n".join(f"#{item['id']} {item['role']}：{item['content']}" for item in events) or "暂无对话记录")
            return True
        if command == "/compress":
            summary = self.agent.conversation.compress()
            print(summary or "尚未达到压缩阈值；所有原始事件仍已保存")
            return True
        if command == "/learn":
            if len(parts) < 2:
                raise ValueError("用法：/learn 待验证的陈述")
            learned = self.agent.learn(line.split(None, 1)[1])
            candidate = learned["candidate"]
            print(f"学习候选 #{candidate['id']}，状态：{candidate['status']}；证据：{len(candidate['evidence'])}；已执行复检与反思")
            return True
        if command == "/candidates":
            status = parts[1] if len(parts) > 1 else None
            items = self.agent.learner.list_candidates(status=status)
            print("\n".join(
                f"#{item['id']} [{item['status']}] 权威启发分={item['authority_score']} 独立来源={item['independent_sources']}：{item['statement']}"
                for item in items
            ) or "暂无学习候选")
            return True
        if command == "/accept":
            if len(parts) != 2:
                raise ValueError("用法：/accept 候选ID")
            candidate = self.agent.learner.accept(int(parts[1]))
            print(f"候选 #{candidate['id']} 已经人工晋级并写入本地知识；不表示神经网络权重已训练")
            return True
        if command == "/reject":
            if len(parts) < 3:
                raise ValueError("用法：/reject 候选ID 原因")
            candidate = self.agent.learner.reject(int(parts[1]), line.split(None, 2)[2])
            print(f"候选 #{candidate['id']} 已拒绝")
            return True
        if command == "/reflect":
            print(self.agent.review_learning())
            return True
        if command == "/thoughts":
            print(self.agent.thought_modules.list() or "暂无衍生思考模块")
            return True
        if command == "/derive":
            if len(parts) != 3:
                raise ValueError("用法：/derive 名称 基础模块1,基础模块2（不评分时默认禁用）")
            record = self.agent.thought_modules.derive(parts[1], parts[2].split(","))
            print(record)
            return True
        if command == "/toggle_thought":
            if len(parts) != 3:
                raise ValueError("用法：/toggle_thought 模块ID on|off")
            print(self.agent.thought_modules.set_enabled(int(parts[1]), parts[2].casefold() in {"on", "true", "1"}))
            return True
        if command == "/export_samples":
            destination = parts[1] if len(parts) > 1 else "training_samples.jsonl"
            count, path = self.agent.export_samples(destination)
            print(f"已导出 {count} 条样本到 {path}；尚未进行任何模型训练")
            return True
        if command == "/model":
            if len(parts) == 1:
                print({"current": self.agent.model.status(), "registered": self.agent.models.names()})
                return True
            if len(parts) == 3 and parts[1] == "use":
                self.agent.switch_model(parts[2])
                print(f"已切换本地模型：{parts[2]}")
                return True
            raise ValueError("用法：/model 或 /model use local_gguf")
        if command == "/brains":
            print(self.agent.brain_policy.status())
            return True
        if command == "/training":
            print(self.agent.autonomous.status())
            return True
        if command == "/train_now":
            self.agent.autonomous.notify(force=True)
            print("已提交自主候选训练请求；使用 /training 查看状态")
            return True
        if command == "/rollback_training":
            print(self.agent.rollback_last_promotion())
            return True
        if command == "/optimize":
            if len(parts) < 2:
                raise ValueError("用法：/optimize 工作目录中的样本.jsonl [最大步数]")
            report = self.agent.optimize_weights(parts[1], int(parts[2]) if len(parts) > 2 else None)
            print(report)
            return True
        if command == "/evolve":
            if len(parts) < 2:
                raise ValueError("用法：/evolve 改进需求（只生成未执行的代码提案）")
            print(self.agent.propose_evolution(line.split(None, 1)[1]))
            return True
        if command == "/evolution":
            print(self.agent.evolution.list() or "暂无代码演化提案")
            return True
        if command == "/artifacts":
            print(self.agent.artifacts.list(limit=int(parts[1]) if len(parts) > 1 else 20) or "暂无已登记成果")
            return True
        if command == "/verify_artifact":
            if len(parts) < 2:
                raise ValueError("用法：/verify_artifact 成果ID [版本]")
            print(self.agent.artifacts.verify(parts[1], int(parts[2]) if len(parts) > 2 else None))
            return True
        if command == "/adviser":
            if len(parts) != 2 or parts[1] != "use_main":
                raise ValueError("用法：/adviser use_main；显式把当前本地模型注册为顾问，不是新增模型")
            from network.external import LocalGenerativeAdapter
            from models.generative import BaseGenerativeModel
            if not isinstance(self.agent.model, BaseGenerativeModel):
                raise ValueError("当前模型不支持生成式顾问能力")
            self.agent.external_gateway.register(
                LocalGenerativeAdapter(self.agent.model, "local_adviser", ["reasoning", "writing"]), replace=True,
            )
            print("已注册当前本地模型为顾问；调用仍需批准，建议仍需独立验证")
            return True
        if command == "/external":
            if len(parts) < 2:
                raise ValueError("用法：/external 求助目标；需先用 /adviser use_main 或程序接口注册适配器")
            print(self.agent.request_external_help(line.split(None, 1)[1]))
            return True
        if command == "/status":
            print(self.agent.status())
            return True
        raise ValueError("未知 CLI 命令，输入 /help 查看帮助")
