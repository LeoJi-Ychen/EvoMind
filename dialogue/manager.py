from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from learning.continual import ContinualLearner
from reasoning.base import Thought


@dataclass(slots=True)
class DialogueReply:
    text: str
    supported: bool = True
    learning: dict[str, Any] | None = None


class DialogueManager:
    def __init__(self, agent_name: str, learner: ContinualLearner, network_enabled: bool = False, auto_observe: bool = True) -> None:
        self.agent_name = agent_name
        self.learner = learner
        self.network_enabled = network_enabled
        self.auto_observe = auto_observe

    def respond(self, text: str, thought: Thought, task_id: str) -> DialogueReply:
        language = thought.by_module("language")
        speech_act = language.metadata.get("speech_act", "statement") if language else "statement"
        risk = thought.by_module("risk")
        if risk and risk.metadata.get("risk_detected"):
            return DialogueReply("我不能协助高风险或越权操作。可以改为讨论防御、安全审计或本地实验设计。")
        if speech_act == "greeting":
            return DialogueReply("你好，我可以进行基于本地上下文的对话，也可以计算、查阅本地知识和管理记忆。我的回答会标注依据；不知道时会明确说明。")
        if speech_act == "identity_question" or any(token in text.casefold() for token in ("你能做什么", "你的能力")):
            return DialogueReply(
                f"我是 {self.agent_name}。当前使用本地规则、并行分析、词元检索和经验管理，不是大语言模型。"
                "我会保存对话并生成压缩索引，将学习信息先隔离为候选知识，经复核后才用于正式知识库。"
            )
        if any(token in text.casefold() for token in ("预测明天", "预测股票", "写一首诗", "生成图片", "入侵", "执行系统命令", "执行shell", "run command")):
            return DialogueReply(
                "暂不支持或无法理解：该请求属于开放式生成、预测或受限系统操作；当前系统不会编造能力，也不会执行任意命令。",
                supported=False,
            )

        knowledge = thought.by_module("knowledge_association")
        if speech_act == "question" and knowledge and knowledge.evidence:
            best = knowledge.evidence[0]
            return DialogueReply(
                f"根据本地知识[{best.get('id')}]《{best.get('title', '未命名')}》：\n{best.get('content', '')}\n"
                f"来源：{best.get('source', '未知')}；词元相关度：{best.get('relevance', 0)}。请结合来源判断。"
            )
        memory = thought.by_module("memory_association")
        if speech_act == "question" and memory and memory.evidence:
            best = memory.evidence[0]
            return DialogueReply(
                f"我在本地记忆中找到：{best.get('content', '')}\n"
                f"记录时间：{best.get('created_at', '未知')}。这是历史记录，不代表我已验证其现实正确性。"
            )

        if speech_act == "question":
            suggestion = "可以使用“联网检索 关键词”主动查询。" if self.network_enabled else "联网默认关闭；如需资料检索，请先在配置中显式启用。"
            return DialogueReply(
                "我目前没有足够的本地依据可靠回答这个问题，不会补造事实。"
                f"你可以补充上下文、导入知识，或告诉我需要记住的信息。{suggestion}"
            )
        if speech_act == "opinion":
            return DialogueReply("我已记录这条观点。它属于对话记忆；除非你明确要求，我不会把它当成已验证的公共事实。")
        learning = self.learner.observe(text, task_id) if self.auto_observe else None
        if learning:
            candidate = learning["candidate"]
            return DialogueReply(
                f"我已记录你的描述，并抽取为学习候选 #{candidate['id']}，当前状态为 {candidate['status']}。"
                "系统已执行冲突复检和历史计算复算；候选尚未因此成为正式知识。"
                f"可输入 /accept {candidate['id']} 人工复核后晋级，或 /candidates 查看证据。",
                learning=learning,
            )
        return DialogueReply(
            "我已记录这段内容。目前我能识别其中的局部语言线索，但没有足够把握推断隐含意图。"
            "如果你想让我执行操作，请使用“计算”“读取文件”等明确表达；如果只是交流，可以继续补充上下文。"
        )
