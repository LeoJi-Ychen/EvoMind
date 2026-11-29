from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from models.base import ModelResponse


@dataclass(slots=True)
class Decision:
    kind: str
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    response: str | None = None
    supported: bool = True


class DecisionMaker:
    INTENT_TOOLS = {
        "calculate": ("calculator", "expression"),
        "datetime": ("datetime", None),
        "file_read": ("file_read", "path"),
        "file_write": ("file_write", None),
        "file_search": ("file_search", "pattern"),
        "knowledge": ("knowledge", None),
        "remember": ("memory", None),
        "recall": ("memory", None),
        "memory_manage": ("memory", None),
        "system_info": ("system_info", None),
        "task_history": ("task_history", None),
        "web_search": ("web_search", "query"),
        "web_fetch": ("web_fetch", "url"),
        "web_learn": ("web_learn", "url"),
        "image_analyze": ("image_analyze", "path"),
        "video_analyze": ("video_analyze", "path"),
        "audio_transcribe": ("audio_transcribe", "path"),
        "long_text_summary": ("long_text_summary", None),
        "image_generate": ("image_generate", "prompt"),
        "code_write": ("code_write", "prompt"),
        "document_read": ("document_read", "path"),
        "document_write": ("document_write", None),
        "music_analyze": ("music_analyze", "path"),
        "music_generate": ("music_generate", "prompt"),
        "song_generate": ("song_generate", "prompt"),
        "audio_generate": ("audio_generate", "text"),
        "video_generate": ("video_generate", "prompt"),
        "narrative_write": ("narrative_write", "prompt"),
        "audio_book_generate": ("audio_book_generate", "prompt"),
    }

    def decide(self, prediction: ModelResponse) -> Decision:
        if prediction.intent == "help":
            return Decision(kind="response", response=self.help_text())
        if prediction.intent in {"dialogue", "semantic_dialogue"}:
            return Decision(
                kind="response", response=str(prediction.parameters.get("response", "")),
                supported=bool(prediction.parameters.get("supported", True)),
            )
        if prediction.intent == "creative":
            return Decision(
                kind="response", response="歌词和文章创作需要已加载的EvoMind本地生成核心，当前规则模型不伪造作品。",
                supported=False,
            )
        if prediction.intent == "unknown":
            reason = prediction.unsupported_reason or "无法识别该指令，请使用更明确的本地操作描述"
            return Decision(
                kind="response",
                response=f"暂不支持或无法理解：{reason}。输入“帮助”查看可用指令。",
                supported=False,
            )
        if prediction.intent.startswith("tool:") and prediction.intent[5:].strip():
            return Decision(
                kind="tool", tool_name=prediction.intent[5:].strip(),
                arguments=dict(prediction.parameters),
            )
        mapping = self.INTENT_TOOLS.get(prediction.intent)
        if mapping is None:
            return Decision(
                kind="response",
                response=f"意图 {prediction.intent} 尚未配置可执行行为。",
                supported=False,
            )
        tool_name, required = mapping
        if required and not prediction.parameters.get(required):
            return Decision(
                kind="response",
                response=f"缺少必要参数 {required}，请补充后重试。",
                supported=False,
            )
        return Decision(kind="tool", tool_name=tool_name, arguments=dict(prediction.parameters))

    @staticmethod
    def help_text() -> str:
        return (
            "可用本地指令（支持中英文）：\n"
            "- 计算 2*(3+4) / calculate sqrt(16)+2\n"
            "- 现在几点 / 今天日期 / current time\n"
            "- 记住 我喜欢离线AI / 查询记忆 离线AI\n"
            "- 修改记忆 1 内容 新内容 / 删除记忆 1 / 清空记忆\n"
            "- 导出记忆 backup.json / 导入记忆 backup.json\n"
            "- 查询知识 关键词 / 添加知识 标题 | 内容 | 标签\n"
            "- 修改知识 1 | 新标题 | 新内容 | 标签 / 删除知识 1 / 导入知识 notes.md\n"
            "- 读取文件 notes.txt / 搜索文件 *.txt\n"
            "- 写入文件 notes.txt 内容 你好（覆盖已有文件时需确认）\n"
            "- 系统信息 / 任务历史\n"
            "- 联网检索 关键词 / 联网查阅 https://... / 联网学习 https://...（缺资料时可自动研究）\n"
            "- 分析图片 文件 a.png / 转写音频 文件 a.mp3 / 分析视频 文件 a.mp4\n"
            "- 分析音乐 文件 a.mp3 / 生成音乐 风格（区分声学/CLAP 候选、神经生成与程序化配乐）\n"
            "- 读取文档 report.docx / 创建 Word、PDF、Excel 文档（真实生成并回读）\n"
            "- 生成图片 描述 / 生成音频 文本 / 生成视频 描述（输出 PNG/MP3/MP4）\n"
            "- 编写 Python 项目 需求（分文件契约、有限定稿、语法与接口校验；不自动执行不可信代码）\n"
            "- 写剧本/长篇小说 主题 / 生成有声书 主题（分场圣经与章节）\n"
            "- 普通对话会并行分析并记录；候选学习使用 /learn、/candidates、/accept、/reflect\n"
            "复合任务可用“然后”“接着”或分号分隔；后续步骤可用 {{previous}} 引用前一步结果。\n"
            "CLI 命令：/help /history /memory [词] /clear /debug on|off /stop /quit\n"
            "反馈命令：/feedback 任务ID 评分[1-5] [评论]；/correct 任务ID 正确结果\n"
            "学习反思：/learn 陈述 /candidates /accept ID /reject ID 原因 /reflect\n"
            "对话与模块：/conversation /compress /thoughts /derive 名称 模块1,模块2\n"
            "本地模型与演化：/model /model use local_gguf /brains /evolve 需求 /evolution\n"
            "候选权重训练：/optimize 样本.jsonl [步数]；/training /train_now /rollback_training\n"
            "成果：/artifacts /verify_artifact 成果ID [版本]\n"
            "可选外部顾问：/adviser use_main /external 目标（默认无外部适配器；结果未验证）"
        )
