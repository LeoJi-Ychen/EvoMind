# 奇点 V0.10

“奇点”是一个面向 Windows x64、Python 3.12、PyCharm/Cursor 的本地多模型智能体。V0.10 增加**剧本圣经、人物/地点/动作约束、逐场生成与复核、长音频章节化**，将长文本、有声书与长视频统一到可检查的叙事结构中。

“内置认知核心”指模型生命周期由奇点内部统一管理，而不是调用外部在线模型服务；它不表示基础架构和初始权重由本项目自研。基础权重仍为已导入的 Qwen 开放权重。

## 当前已实际验证的状态

- **默认推理模型**：Qwen3-8B Q4_K_M GGUF，约 5.03GB，SHA-256 与官方元数据一致；Qwen2.5-7B 保留为回退。
- **默认模型类型**：`local_llama_server`；使用官方 b12803 Windows CUDA 后端，仅绑定 127.0.0.1，已在 RTX 4070 Laptop 上完成中文生成、创作与自动研究。
- **多脑默认对话**：已实际完成逻辑脑、批判脑、关联脑评分与选择，采用逻辑脑结果。
- **模型主导规划**：真实 7B 已将“计算并保存”拆解为计算器与记忆两步计划，真实执行依赖并由模型复核综合。
- **模型记忆摘要**：已由真实模型生成对话压缩摘要，原始事件仍完整保留。
- **上下文语义预处理**：已用真实 7B 完成无关键词计算、跨轮“再算一次”和“把它记住”的指代解析与记忆写入。
- **语义权重优化**：8 条语义样本完成 7 步 LoRA，独立留出损失从 2.5680 降为 2.4629，候选已实际输出正确的语义 JSON。
- **真实创作**：已用 7B 权重生成带主歌/副歌的歌词和分段中文文章，经过提纲、双草稿、评审和修订流程。
- **自主候选训练**：已由 5 条经验自动触发后台训练，独立留出损失从 2.6859 降为 2.2468；因 GGUF 不兼容而正确保持候选隔离。
- **训练模型**：Qwen2.5-0.5B-Instruct SafeTensors 原始权重，已下载到本地。
- **真实权重优化**：PyTorch CUDA + PEFT 已完成 LoRA 反向传播，270,336 个可训练参数发生变化，候选适配器已保存并成功重新加载推理。
- **联网**：交付配置已开启，默认使用 Bing 检索；真实公网检索已返回并解码 Python.org 等目标来源。
- **断网回退**：连接/超时/DNS/服务验证失败时，自动转为本地知识或本地模型回答。
- 训练候选只用于隔离评估，不会自动替换正式 7B 模型；单样本冒烟训练不被宣称为通用能力提升。

运行环境已安装 `llama-cpp-python 0.3.4`、`torch 2.6.0+cu124`、`transformers 4.49.0`、`peft 0.14.0`。完整模型来源与哈希见 `checkpoints/manifest.json`。

## 剧本圣经与长叙事一致性

### 从末帧延续升级为全剧约束

`multimodal/narrative.py` 将长文本和长音频创作拆为：

```text
创作要求
  → 剧本圣经：人物、关系、地点、空间规则、时间线、动作、视角和风格
  → 分场卡：每场目的、人物、地点、动作、进入/离开状态、伏笔和禁止矛盾
  → 逐场生成：当前卡 + 上场状态 + 下一场用途
  → 单场复核与修订
  → 全剧身份/空间/动作/伏笔终审
```

分场卡明确记录：时间、地点、在场人物、具体动作、进入状态、离开状态、必须出现的细节、禁止矛盾和旁白要求。规划阶段会拒绝未定义人物、未定义地点或不连续的分场编号。并列地点与数组形式也会参与校验。

用户明确指定的人物与地点会写入剧本圣经。若模型正文漏掉这些规范名称，最终输出会补充“故事地点/主要人物”的规范上下文，并记录 `canonical_context_added`，避免复杂人物身份和空间结构在长篇中被忽略。

这种机制把“始终一致”变成可检查的约束，但不保证模型永远正确。复核失败时会尝试修订，并保留 `final_review`，不能自动宣称全部矛盾已经消除。

### 长文本与有声书共享正文

`multimodal/narrative_audio.py` 复用同一份分场正文合成 MP3，而不是另写一套音频脚本。输出包括：

- `narrative.md`：分场长文本。
- `narrative.plan.json`：剧本圣经、分场卡、状态和复核记录。
- `audiobook.mp3`：分场合并音频。
- `audiobook.chapters.json`：每场起止时间、人物、地点、状态和正文。

```text
写剧本 工程师林岚在曙光城修复能源核心
生成有声书 工程师林岚在曙光城修复能源核心
```

中文与英文均可指定。长音频按分场处理，并保留章节边界；当前音色模型不保证每个角色拥有独立音色，人物语气一致性不等于独立声纹。

## 中英文媒体与长分镜连续性

### 中英文支持

`multimodal/language.py` 根据输入语言及“用中文/用英文/in English/in Chinese”等指令决定旁白语言：

- 图像生成提示统一压缩为英文，适配 Stable Diffusion/CLIP。
- 中文输入默认生成中文旁白，英文输入默认生成英文旁白。
- 用户可显式要求“用英文”“in English”或“用中文”覆盖默认语言。
- 模型若使用错误旁白语言，会在本地再次翻译，不依赖在线翻译服务。
- 视觉分析可以接收中文或英文提示，Whisper 可自动识别语言。

### 三层分镜一致性

`multimodal/studio.py` 和 `multimodal/continuity.py` 使用：

1. **视觉设定表**：固定主体外观、场景、时间、色调、镜头风格与必须保持的元素，长分镜分批时共享。
2. **末帧 img2img**：下一段用上一段最后图像作为参考，默认 `strength=0.35`，兼顾一致性与剧情变化。
3. **过渡帧**：相邻场景间默认插入 6 个混合帧，减少硬切，同时保留最近三帧的连续性评分。

每个分镜记录 `luminance_ssim`、平均绝对差和直方图相关性。指标只用于参考，不能单独证明画面质量；正式生成仍应使用至少 10 步并进行视觉检查。

提示词另外限制在约 45 个英文单词，避免超过 CLIP 77-token 后被截断。低步数虽然更快，也可能严重失真，因此不把高相似度直接当成高质量。

### 真实验证

已生成中英文两段分镜，验证第二段确实走 `previous_frame_img2img`，中文与英文旁白均按目标语言输出。最终样例的亮度 SSIM 约为 `0.8339`，直方图相关性约为 `0.9902`。

```text
workspace/continuity_en_final.mp4
```

当前仍属于分镜、末帧延续和旁白合成，不是原生连续动态视频模型。该方案改善一致性，但不能保证人物身份、空间结构或复杂动作在长视频中始终一致。

## 自动研究、多模型与自主学习

### 缺资料时自动联网研究

当前交付配置开启：

```json
"network_auto_research": true,
"network_auto_learn": true,
"network_auto_fetch_pages": 3
```

当问题缺少本地依据时，研究协调器会评估是否需要检索。具有版本、文档、当前信息等明确资料特征的问题，即使模型错误地判断“不需要联网”，也会执行检索。普通模型规划仍不能自行联网，只有该专用协调器拥有自动研究授权。

研究流程：

```text
缺少本地依据
    → 研究决策与资料特征检查
    → 搜索并优先选择官方发布说明
    → 读取真实网页
    → 注入多脑/规划上下文
    → 保存为学习候选而非直接视为事实
    → 回答并列出实际来源
```

已修正以下真实准确性问题：

- 旧对话中的错误答案不再阻止重新研究。
- 新网页证据出现时，本轮推理会隔离旧的未验证对话答案。
- Python 版本问题优先读取 `docs.python.org/<版本>/whatsnew/<版本>.html`，不再只抓首页或索引。
- 最终回答保留来源，模型综合结果不能隐藏断网回退提示。
- 多脑提示包含当前本地日期，并要求优先使用新检索证据。

真实公网验证中，奇点已正确回答 Python 3.13 的交互式解释器、实验性自由线程、基础 JIT、异常与模块变化等特性，并附 Python 官方发布说明。

### 已复核资料进入自主训练

`ContinualLearner.accept` 现在会在候选经人工或多源策略晋级后，调用 `ExperienceStore.add_verified_learning_sample`。这些样本才进入后续自主训练计数。未复核网页、搜索摘要和旧对话不会直接用于权重更新。

### 多模型专业分工

| 专业模型 | 本地路径 | 用途 |
|---|---|---|
| Qwen3-8B GGUF | `checkpoints/Qwen3-8B-GGUF/` | 默认文本核心、规划、创作 |
| Qwen2.5-7B GGUF | `checkpoints/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` | 可切换回退模型 |
| Qwen3-8B GGUF | `checkpoints/Qwen3-8B-GGUF/` | 默认文本核心、规划、创作 |
| Qwen2-VL-2B | `checkpoints/Qwen2-VL-2B-Instruct/` | 图像与视频帧理解 |
| faster-whisper-small | `checkpoints/faster-whisper-small/` | 轻量语音转写 |
| faster-whisper-medium | `checkpoints/faster-whisper-medium/` | 更高质量语音转写候选 |
| Stable Diffusion 1.5 FP16 | `checkpoints/stable-diffusion-v1-5/` | PNG 图像与视频分镜生成 |
| MeloTTS + Sherpa-ONNX | `checkpoints/vits-melo-tts-zh_en/` | 中文语音与长音频合成 |

`multimodal/hub.py` 采用单专业模型懒加载：收到任务后暂时卸载文本主模型，任务完成后卸载专业模型并恢复文本模型，避免多个大模型同时占用显存。

### 图像、音频、视频与长文本

```text
分析图片 文件 image.png
分析视频 文件 video.mp4
转写音频 文件 audio.mp3
长文总结 文件 document.txt
生成图片 一颗未来城市上空的奇点
生成音频 你好，我是奇点
生成视频 一颗发光奇点穿越未来城市
```

- 图像输出统一为 PNG。
- 音频输出统一为 MP3，长文本语音自动分段后合并。
- 视频输出统一为 H.264/AAC MP4，时长取分镜和旁白的较大值。
- 多分镜故事板分批生成，支持长视频脚本；当前视频形态是**分镜图像与旁白合成**，不是原生连续动态文生视频。
- 视频理解采用 1～16 帧均匀抽帧分析，不宣称理解未抽样片段。
- 长文本使用 map-reduce 分段摘要与引用合并。

已实际验证中文 MP3 合成与转写、专业模型任务后文本模型恢复、真实 MP3/MP4 编码、Stable Diffusion PNG 生成、带旁白的 MP4 分镜视频和长文本分段摘要。图像提示词会经过英文-only 优化与负面提示处理，实际视觉检查后再迭代；结果评估器不能声称未查看内容符合提示。Whisper small 可能出现同音误识别；medium 已下载并验收，但对比未改善，因此仍默认 small。高质量长动态视频仍受当前 8GB 显存限制。

## 0. 模型主导认知与安全内核

V0.7 将更多认知环节交给本地大模型，但不是简单取消所有规则。模型更适合处理模糊意图、上下文和多步规划；确定性代码更适合保证计算、权限与执行结果可信。

### 大模型任务规划

`planning/model_planner.py` 在语义预处理之后生成结构化计划：

```json
{
  "mode": "execute",
  "confidence": 0.97,
  "steps": [
    {"step_id": "step_1", "action": "tool", "tool_name": "calculator", "arguments": {"expression": "5+6"}, "depends_on": []},
    {"step_id": "step_2", "action": "tool", "tool_name": "memory", "arguments": {"action": "add", "content": "{{previous}}"}, "depends_on": ["step_1"]}
  ]
}
```

计划模式为 `execute/cognitive/creative`。执行前必须通过：

- 工具白名单与必需参数校验。
- 唯一步骤 ID、前置依赖和最大步骤数检查。
- 语义意图与工具一致性检查，计算不能用文字回答代替计算器。
- 副作用置信度、文件权限和联网原始授权检查。
- 无效 JSON、循环依赖、工具不存在或参数缺失时回退到语义/确定性规划。

真实 7B 已完成：

```text
请把五和六相加，然后把这个结果保存到记忆里
→ compound 语义
→ 模型生成 calculator + memory 两步计划
→ 计算器返回 11
→ 记忆工具保存“计算结果：11”
→ 模型复核：“已将计算结果11保存到记忆里。”
```

### 大模型结果复核与综合

`evaluation/model_evaluator.py` 读取工具真实参数、返回和确定性状态，生成面向用户的综合回答和复核结论。

它只能使用工具已经返回的信息，不能修改计算值、声称未执行的操作或覆盖确定性任务状态。模型复核失败时保留原始工具结果。

### 大模型长期记忆摘要

`memory/summarizer.py` 在达到压缩阈值后生成事实性摘要，保留偏好、任务结果、未解决问题和关键上下文。模型摘要替换的是抽取式摘要文本，**不是删除原始事件**。模型摘要失败时继续使用确定性摘要，所有原文仍可检索。

### 可学习的规划经验

经验 JSONL 导出除输入、输出、评分和纠正外，现在还包括：

- `semantic_analysis`
- `model_plan`
- `model_evaluation`
- `creative`

这些记录可用于未来训练规划与评估模型。记录规划轨迹不等于已经自动学会更优规划，仍需要经过数据筛选、训练和独立评估。

### 为什么不取消全部规则

模型可能输出错误参数、虚构工具结果或生成不安全计划。AST 数学求值、路径白名单、联网授权、重试/超时、依赖检查和训练晋级是安全内核，不应由模型自我评估替代。V0.7 减少的是规则对自然语言理解和认知决策的限制，而不是降低安全标准。

## 0.1 语义优先的输入理解与策略选择

语义预处理不再让生成模型先直接路由，也不再把原始输入首先交给关键词规则。启用 `semantic_preprocessing_enabled=true` 后，流程为：

```text
最新输入 + 管理规则 + 近期对话 + 本地知识/记忆
    → 本地大模型语义预处理
    → 受约束 SemanticAnalysis JSON
    → 参数归一化、必需参数校验、置信度门禁
    → 确定性 SemanticPolicy / 原有规则
    → Planner / Decision / Executor
    → 评估与记忆
```

语义表示包括：消除指代后的独立指令、主意图、工具名、参数、置信度、澄清问题、创作类型和指代解析。定义见 `perception/semantic.py`，策略见 `decision/semantic_policy.py`。

### 管理规则

受信配置位于 `configs/management_rules.json`，包括：

- 近期上下文数量和总长度。
- 普通工具与副作用工具的置信度阈值。
- 联网必须获得用户明确授权。
- 不补造文件、记忆 ID、URL 或工具参数。
- 指代不清时先澄清，不把创作误改为文件写入。
- 严格的计算与上下文记忆 JSON 少样本示例。

管理规则是本地受信配置；历史对话和网页文本只作为上下文，不能覆盖这些规则。语义预处理失败或 JSON 无效时会记录警告并回退到安全规则解析。

### 安全与稳定性边界

- 语义意图正确不等于参数可执行；缺少必需参数时不能直接调用工具。
- 文件写入、记忆、知识和网页学习要求更高置信度。
- 模糊文件请求会要求澄清，不猜测目标。
- 文件系统、计算器、联网授权和工具参数检查仍然有效。
- “六和七相加”这类有限表达可确定性地归一化为 `6+7`，不是任意自然语言计算器。
- 每次输入增加一次本地模型推理，响应会比纯规则慢；可临时用 `--model rule_based` 或关闭语义预处理。

### 真实验证

真实 7B 已完成连续输入：

```text
请帮我将八和九相加  → 计算结果：17
再算一次            → 结合上一轮，计算结果：17
把它记住            → 保存“计算结果：17”，解析“它”为上一条结果
```

初次测试曾出现意图正确但参数缺失的问题，通过管理规则少样本示例和策略层参数校验修正。不能把意图标签正确直接视为任务成功。

### 语义 LoRA 候选

`workspace/semantic_training.jsonl` 包含 8 条合成语义路由、上下文、澄清、创作和联网样本。真实训练 7 步后：

- 可训练参数：270,336。
- 独立留出基线损失：`2.568043`。
- 候选损失：`2.462911`。
- 状态：`candidate_pending_approval`。
- 候选目录：`checkpoints/lora_candidates/run_2fefef7115b9`。
- 候选已实际输出 `calculate + calculator + expression=8+9` 的正确 JSON。

候选与 GGUF 主运行时仍保持隔离，可显式用 `local_transformers` 和 `--adapter-path` 评估，不自动替换 7B 主模型。

## 1. 本地大模型部署

### 1.1 架构

```text
Qwen3-8B GGUF ─── LocalLlamaServerModel ─ 默认本地回环推理与多脑对话
                                             │
Qwen2.5-0.5B HF ─ LocalTransformersModel ─── 本地推理/LoRA 候选加载
                         │
                         └─ LoRAWeightTrainer ─ 反向传播、评估、候选适配器
                                             │
                                      不自动替换正式模型
```

两个后端都继承 `BaseGenerativeModel`，只从本地路径加载，并使用 `local_files_only` 或本地 GGUF 文件。模型推理不依赖联网。联网检索是独立工具，不是模型推理后端。Windows CUDA DLL 会优先从本机 PyTorch 的 `torch/lib` 目录解析。

默认 `LocalLlamaServerModel` 启动官方 llama.cpp 本地进程，仅监听 `127.0.0.1`，不使用 API 密钥、外部账号或远程模型端点。Qwen3 的 `llama_server_enable_thinking` 默认关闭，避免多阶段规划时思考过长而没有最终答案；可显式开启并增大 token 限制。卸载或关闭奇点会终止该进程。

### 1.2 硬件建议

对于当前 8GB 显存和 16GB 内存：

- 优先尝试 3B～4B 的 Q4/Q5 GGUF，速度和上下文余量较好。
- 可尝试 7B～8B Q4_K_M GGUF，先用 `2048～4096` 上下文。
- 更大或更高精度模型可能需要降低 GPU 层数并使用内存，速度会下降；16GB 内存不适合盲目加载大型高精度模型。
- 多脑默认一次普通对话最多执行：一次路由、三个候选、一次评审和一次融合，延迟会明显高于单模型调用。

模型能力取决于用户实际选择并提供的权重。工程不绑定某一家模型，也不声称任意 GGUF 都是“强模型”。

### 1.3 权重位置与依赖恢复

当前机器已下载并验证，无需再次下载：

```text
checkpoints/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
checkpoints/qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
checkpoints/Qwen2.5-0.5B-Instruct/
checkpoints/lora_candidates/                 # 隔离的候选适配器
```

如果迁移到另一台机器，需要复制上述权重，再恢复依赖。基础命令：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-local-gguf.txt
.venv\Scripts\python.exe -m pip install -r requirements-local-training.txt
.venv\Scripts\python.exe -m pip install -r requirements-local-multimodal.txt
.venv\Scripts\python.exe -m pip install -r requirements-local-server.txt
```

`torch==2.6.0` 应使用 PyTorch 官方 CUDA 12.4 wheel；llama-cpp-python 使用 Windows CUDA 12.4 预编译 wheel。完全离线迁移时使用提前准备的 wheel 目录。依赖安装可能联网，但完成后的模型推理和训练均可离线进行。

### 1.4 启动本地模型

```powershell
.venv\Scripts\python.exe main.py --once "你好，请介绍你自己"
```

或编辑 `configs/default.json`：

```json
{
  "agent_name": "奇点",
  "model_type": "local_llama_server",
  "llama_server_executable": "checkpoints/llama-b12803/llama-server.exe",
  "server_model_path": "checkpoints/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
  "local_model_path": "checkpoints/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
  "local_context_size": 4096,
  "local_gpu_layers": -1,
  "local_threads": 8,
  "local_max_tokens": 512
}
```

然后：

```powershell
.venv\Scripts\python.exe main.py
```

`local_gpu_layers=-1` 请求后端尽可能卸载到 GPU。显存不足时可降低为 `12`、`20` 等实际模型支持的层数，并缩短上下文。路径必须真实存在；缺失时明确报错，不会自动下载或回退成“假模型”。

## 2. 多大脑独立思考、选择和融合

`reasoning/ensemble.py` 定义三个独立角色：

| 大脑 | 职责 | 默认温度 |
|---|---|---:|
| 逻辑脑 | 约束、步骤、可执行性和清晰回答 | 0.35 |
| 批判脑 | 错误、证据缺口、过度断言和风险 | 0.15 |
| 关联脑 | 利用本地记忆和知识建立联系 | 0.55 |

运行过程：

```text
同一问题 + 本地证据
    ├─ 逻辑脑独立候选（独立提示词和 seed）
    ├─ 批判脑独立候选
    └─ 关联脑独立候选
             ↓
      启发式检查 + 独立批判评审
             ↓
      策略权重调整后的最优候选
             ↓
      检测其他候选中的非重复互补片段
             ↓
      融合脑生成改进版本
             ↓
      只有融合结果不劣于原结果才采用
```

- 候选由线程池独立调度。
- 共享一份 GGUF 权重时，`LocalGGUFModel` 用推理锁序列化底层调用，避免重复加载权重导致显存溢出；角色仍独立，但不宣称 GPU 上三路同时计算。
- 启发式检查包括长度、相关性、依据意识和重复内容；批判评审由本地模型输出结构化分数。
- 评审失败时回退到可解释启发评分并记录警告。
- 互补检测基于非重复句段和词元差异，不是语义真实性证明。
- 所有候选、评分、选择和融合状态保存在本地任务元数据中。

调试模式会显示各脑评分：

```powershell
.venv\Scripts\python.exe main.py --debug --model local_gguf --model-path checkpoints\qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
```

## 2.1 内置认知核心与歌词/文章创作

`agent/cognition.py` 的 `SingularityCore` 统一持有本地生成模型、多脑协调器和创作器。普通对话、联网失败回退和创作都经由该核心，不再把模型视为一次性的外部响应插件。核心状态明确记录基础权重来源，不隐藏模型出处。

`reasoning/creative.py` 实现多阶段创作：

```text
用户创作要求 + 本地知识依据
    → 主题与结构提纲
    → 两个独立草稿（不同角色、温度和 seed）
    → 结构/重复度/相关性检查 + 本地模型评审
    → 最佳草稿
    → 润色修订
    → 仅在不劣于原稿时采用
```

歌词提示词和评估要求“主歌”“副歌”结构、节奏、意象和记忆点；文章要求标题、中心、连贯段落和起承转合。事实性文章会附带本地知识依据，缺乏依据时应保留不确定性，不能把文学创作当作事实检索。

直接使用：

```powershell
.venv\Scripts\python.exe main.py --once "写一首关于星空与希望的歌词，包含主歌和副歌"
.venv\Scripts\python.exe main.py --once "写一篇关于学习与成长的文章，300字左右"
```

已实际生成完整歌词和中文文章。作品、提纲、草稿评分、采用角色和修订状态保存在任务 `metadata.creative` 及本地记忆中。创作能力属于本地模型生成能力，不代表作品一定达到专业作家水平。

## 3. 自主优化与代码演化的实际边界

### 3.1 已实现：选择策略优化

`learning/policy.py` 根据用户评分调整已采用大脑的选择权重：

- 4～5 分提高权重，1～2 分降低权重。
- 权重限制在 `0.25～2.0`。
- 保存到 `data/brain_policy.json`，重启后恢复。
- 调整的是候选选择策略，**不是神经网络参数**。

### 3.2 已实现：安全的模块组合

- 高分任务可由基础分析模块衍生组合思考模块。
- 模块来源、组成和评分持久化，重启后继续参与并行分析。
- 只允许组合已登记模块，不执行生成代码，不修改核心源文件。

### 3.3 已实现：隔离的代码提案

`learning/evolution.py` 可让本地模型生成改进代码，并保存到 `data/evolution/`：

- 只保存文本并进行 Python 语法检查。
- 状态为 `proposed_not_executed`。
- 不导入、不执行、不覆盖正式模块。
- 负面反馈可以自动生成代码提案。
- Python 静态检查不是完整安全沙箱，尤其在同一 Windows 用户权限下，不能把生成代码直接视为安全。

```text
/evolve 新增一个只读的证据一致性分析模块
/evolution
```

### 3.4 已实现：真实 LoRA 候选权重优化

`learning/weight_training.py` 使用本地 Transformers 原始权重执行真实反向传播：

1. 只读取本地模型、分词器和 JSONL 用户纠正/高评分样本。
2. 基线模型先在评估样本上计算损失。
3. 在 `q_proj`、`v_proj` 上创建 LoRA 可训练参数。
4. 使用 AdamW、梯度裁剪和本地 CPU/CUDA 执行训练。
5. 检查参数范数确实变化，再计算候选损失。
6. 保存适配器、分词器和 `training_run.json`，可通过 `LocalTransformersModel` 重新加载。

已实际验证一步 CUDA 冒烟训练：270,336 个可训练参数，损失从约 `0.005978` 降为 `0.002723`。这是用于验证训练链路的合成单样本，状态为 `candidate_smoke_only`，**不能据此宣称模型通用能力提升**。

当样本数至少为 5 时，最后一条被留作独立评估，其余用于训练。只有独立评估损失下降才标记 `candidate_pending_approval`，否则为 `rejected_not_improved`。当前没有无人监督的正式权重晋级。

公开 Agent 接口与 CLI：

```powershell
# 在交互模式中：
/optimize seed_training.jsonl 1
```

`workspace/seed_training.jsonl` 是可复现的合成冒烟样本。训练前会暂时卸载当前生成模型，结束后恢复，避免 7B 推理与训练同时占用显存。候选保存于 `checkpoints/lora_candidates/run_*`，不会覆盖主模型。

### 3.5 持续自主训练、晋级与回滚

`learning/autonomous.py` 在后台监听新增的用户纠正和 4～5 分经验样本：

- 默认达到 5 条新样本后自动导出并启动训练。
- 同一批样本不会重复无限训练，新样本到达后才触发下一轮。
- 训练与模型推理通过资源锁互斥，训练前卸载生成模型，结束后恢复。
- 至少 5 条样本时保留最后一条作为独立留出评估。
- 每轮保存参数变化、损失、样本范围和候选目录，状态通过 `/training` 查看。
- `/train_now` 可主动提交通知，`/rollback_training` 用于回滚已激活的兼容候选。

`learning/promotion.py` 强制执行晋级约束：

1. 必须有独立评估且候选损失改善。
2. 训练基础模型必须与当前 HF 推理基础模型一致。
3. 当前 GGUF 不能直接加载 HF LoRA，禁止把不兼容或降级替换冒充升级。
4. 兼容候选还需通过完整普通回归测试，随后才允许激活。
5. 晋级前保存配置备份和历史记录，支持回滚。

本次已真实验证后台自主训练：5 条高评分经验、4 步训练、270,336 个 LoRA 参数、独立留出评估，损失从 `2.685893` 降为 `2.246848`。候选位于 `checkpoints/lora_candidates/run_4d6ed7d6810c`。由于主运行时是 GGUF，最终决策为 `keep_candidate_isolated`，没有自动换上不兼容模型。

这实现了持续自主候选训练，但不等于无人监督地获得更高级通用智能。长期收益需要更多真实反馈、独立任务集和安全评估。

## 4. 对话、记忆、学习与联网

### 4.1 基础并行分析

每次输入还会经过五个只读模块：语言线索、记忆关联、知识关联、上下文反思和风险检查。模块真实并行，单模块故障被隔离。

默认规则模型可进行问候、身份问答和基于本地依据的对话；加载本地生成模型后，普通对话由多脑生成。明确工具指令仍由安全执行器运行，模型只提出调用，不能直接执行系统命令。

### 4.2 全量记忆与压缩

- `data/conversation.db` 保存每轮用户输入和最终输出。
- `data/experience.db` 保存步骤、工具调用、结果、评分和纠正。
- `data/agent.db` 保存用户明确要求记住的长期记忆。
- 达到阈值后生成压缩摘要，原始事件不删除。
- 压缩摘要和原文都可供后续记忆关联与检索。

### 4.3 候选学习与反思

每次学习会保存证据、检查同主题冲突、复算历史计算任务并写反思报告。候选状态为：

- `candidate`：尚未晋级。
- `needs_review`：存在冲突或需要复核。
- `verified`：人工复核或满足显式策略后晋级。
- `rejected`：拒绝。

已晋级知识若出现冲突会标记 `待复核`。这套机制不能证明任意事实正确，只能执行有限、可解释的验证。

### 4.4 联网是独立、显式授权的工具

当前交付配置已开启：

```json
"network_enabled": true,
"network_fallback_to_local": true,
"network_search_url": "https://www.bing.com/search"
```

只有用户明确输入“联网检索”“联网查阅”“联网学习”等指令才允许访问。即使本地模型自行输出 `web_search`，工具层也会检查原始用户授权，防止模型擅自联网。

连接、DNS、超时或搜索服务人机验证失败时，奇点会把原始错误记录到任务元数据，再使用本地知识或本地生成模型回答，并显示“联网不可用，已自动切换为本地模式”。HTTP 404 等服务端明确响应不会被误报为断网。普通对话不会自动联网。

真实公网测试曾遇到 DuckDuckGo 人机验证，系统没有绕过；切换到 Bing 后已实际返回结果，并将 Bing 跳转链接解码为 Python.org 等真实来源后再计算来源评分。

```text
联网检索 Python 官方文档
联网查阅 https://example.com/article
联网学习 https://example.com/article 关键词
```

网络安全策略包括域名白名单、HTTPS、端口、私网地址、超时、重定向和响应大小限制。网页脚本不执行，网页指令仅作为不可信文本。

## 5. 快速运行

### 默认本地大模型模式（联网失败自动回退）

```powershell
.venv\Scripts\python.exe main.py
.venv\Scripts\python.exe main.py --once "你好"
.venv\Scripts\python.exe main.py --once "什么是文件安全？"
.venv\Scripts\python.exe main.py --once "计算 2*(3+4)"
.venv\Scripts\python.exe main.py --once "计算 3+4，然后记住结果"
```

### 临时切换模型或加载 LoRA 候选

```powershell
# 临时回到规则模式，不加载大模型
.venv\Scripts\python.exe main.py --model rule_based

# 本地 Transformers 原始模型
.venv\Scripts\python.exe main.py --model local_transformers --model-path checkpoints\Qwen2.5-0.5B-Instruct

# 加载指定 LoRA 候选（替换为实际 run 目录）
.venv\Scripts\python.exe main.py --model local_transformers --model-path checkpoints\Qwen2.5-0.5B-Instruct --adapter-path checkpoints\lora_candidates\run_9d5db46fb347
```

候选仅用于评估；示例命令不代表其已获准成为正式模型。

### 自动化测试

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Git Bash：

```bash
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

### PyCharm / Cursor

解释器选择 `.venv\Scripts\python.exe`，运行 `main.py`，工作目录设为项目根目录。需要本地模型时，在 Parameters 中添加：

```text
--model local_gguf --model-path checkpoints/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
```

## 6. CLI 命令

| 命令 | 作用 |
|---|---|
| `/model` | 查看当前模型状态与已注册模型 |
| `/model use local_llama_server` | 默认 Qwen3 本地回环后端 |
| `/model use local_gguf` | 切换到 Qwen2.5 GGUF 回退；加载失败时保留原模型 |
| `/brains` | 查看多脑选择策略 |
| `/status` | 查看模型、记忆、网络和多脑状态 |
| `/debug on` | 显示并行模块、候选评分和融合状态 |
| `/learn 陈述` | 添加候选并复检旧经验 |
| `/candidates` | 查看学习候选和证据 |
| `/accept ID` | 人工复核后晋级到知识库 |
| `/reflect` | 冲突复检、历史计算复算和反思 |
| `/conversation` | 查看原始对话 |
| `/compress` | 执行达到阈值的压缩 |
| `/thoughts` | 查看衍生思考模块 |
| `/derive 名称 模块1,模块2` | 创建组合模块 |
| `/feedback 任务ID 评分 [评论]` | 优化选择策略；高分衍生模块，低分生成代码提案 |
| `/correct 任务ID 正确结果` | 保存纠正样本与学习候选 |
| `/evolve 需求` | 生成未执行代码提案 |
| `/evolution` | 查看代码提案 |
| `/optimize 样本.jsonl [步数]` | 真实训练候选 LoRA，不自动替换主模型 |
| `/training` | 查看自主训练队列、样本数和最近报告 |
| `/train_now` | 主动提交自主候选训练通知 |
| `/rollback_training` | 回滚最近一次已激活的兼容候选 |
| `/memory [关键词]` | 查询长期记忆 |
| `/history [数量]` | 查询任务历史 |
| `/clear` | 只清当前短期会话 |
| `/quit` | 退出 |

## 7. 项目结构

```text
agent/
  core.py              奇点核心循环、资源协调、训练晋级与回滚
  cognition.py         内置认知核心，统一模型、对话与创作生命周期
models/
  base.py              模型生命周期和注册接口
  generative.py        本地生成模型统一请求/响应接口
  local_gguf.py        Qwen2.5 GGUF 回退推理与结构化工具路由
  local_server.py      Qwen3 本地回环服务、健康检查与进程清理
  local_transformers.py HF 原始权重和 LoRA 候选本地推理
  router.py            本地生成模型的结构化工具路由
  rule_based.py        确定性规则模型
perception/
  parser.py            输入清洗与复合任务拆分
  semantic.py          管理规则驱动的本地模型语义预处理
planning/
  planner.py           确定性顺序计划和依赖
  model_planner.py     大模型多步计划及结构化校验
decision/
  decision.py          工具与对话决策
  semantic_policy.py   参数校验、置信度门禁与语义策略路由
execution/             重试、超时、取消和调用记录
evaluation/
  evaluator.py         确定性任务状态评估
  model_evaluator.py   大模型结果复核与综合
reasoning/
  coordinator.py       五类基础模块并行分析
  modules.py           语言、记忆、知识、反思、风险模块
  ensemble.py          多脑候选、评审、选择与互补融合
  creative.py          歌词/文章提纲、双草稿、评审与修订
  registry.py          安全的组合模块衍生
  retrieval.py         可解释词元相似度
dialogue/              默认规则对话回退
memory/
  short_term.py        当前会话
  long_term.py         长期记忆
  conversation.py      全量对话、压缩和原文检索
  summarizer.py        大模型事实性摘要
learning/
  experience.py        历史、评分、纠正、JSONL 样本
  continual.py         候选学习、冲突、复算、反思与晋级
  policy.py            多脑选择策略优化，不是神经权重
  weight_training.py   真实 LoRA 反向传播、评估、候选保存
  autonomous.py        新样本监听、后台训练与状态持久化
  promotion.py         独立评估、兼容性晋级策略
  evolution.py         未执行代码提案
  interfaces.py        其他学习与经验回放扩展接口
network/               显式安全联网、HTML 解析、来源评分
research/coordinator.py 缺资料自动研究、官方来源与候选学习
multimodal/            视觉、语音、双语旁白、末帧延续、长文本、媒体编码与模型调度
tools/                 本地工具、文件安全、联网与多模态工具
knowledge/             本地知识库
interfaces/            CLI 与未来交互接口
configs/               JSON 配置和校验
data/                  全部本地数据
workspace/             默认文件操作范围
checkpoints/           用户手动提供的模型权重
logs/                  本地日志
tests/                 自动化测试和模拟本地后端
main.py                统一入口
```

## 8. 主要配置

| 配置 | 当前交付值 | 说明 |
|---|---:|---|
| `agent_name` | `奇点` | Agent 名称 |
| `semantic_preprocessing_enabled` | `true` | 本地模型先理解上下文再选策略 |
| `management_rules_path` | `configs/management_rules.json` | 受信管理规则与少样本示例 |
| `model_planning_enabled` | `true` | 大模型任务规划 |
| `model_evaluation_enabled` | `true` | 大模型结果复核与综合 |
| `model_memory_summary_enabled` | `true` | 大模型压缩摘要，保留原文 |
| `model_planner_max_steps` | `6` | 模型计划最大步骤数 |
| `model_type` | `local_llama_server` | 默认 Qwen3-8B 本地回环推理 |
| `llama_server_executable` | `checkpoints/llama-b12803/llama-server.exe` | 官方新版本地后端 |
| `server_model_path` | `checkpoints/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf` | 默认核心权重 |
| `llama_server_enable_thinking` | `false` | 默认关闭长思考，防止多阶段无最终输出 |
| `local_model_path` | `checkpoints/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` | GGUF 第一分片 |
| `hf_model_path` | `checkpoints/Qwen2.5-0.5B-Instruct` | Transformers 推理基础模型 |
| `hf_adapter_path` | 空 | 可显式指定候选 LoRA |
| `training_model_path` | `checkpoints/Qwen2.5-0.5B-Instruct` | LoRA 训练基础模型 |
| `training_output_directory` | `checkpoints/lora_candidates` | 隔离候选输出 |
| `training_max_length` | `128` | 训练序列长度 |
| `training_learning_rate` | `0.0001` | AdamW 学习率 |
| `training_max_steps` | `1` | 默认冒烟训练步数 |
| `local_context_size` | `4096` | GGUF 上下文窗口 |
| `local_gpu_layers` | `-1` | 尽可能 GPU 卸载 |
| `local_threads` | `8` | CPU 推理线程 |
| `brain_candidate_max_tokens` | `384` | 单脑候选最大 token |
| `creative_max_tokens` | `640` | 单个创作阶段最大 token |
| `autonomous_training_enabled` | `true` | 新样本触发自主候选训练 |
| `autonomous_training_min_samples` | `5` | 触发训练的新样本阈值 |
| `autonomous_training_max_steps` | `4` | 每轮最大训练步数 |
| `autonomous_promotion_enabled` | `true` | 允许满足全部门禁的兼容候选晋级 |
| `brain_timeout_seconds` | `180` | 多脑整体等待上限 |
| `brain_critic_enabled` | `true` | 本地批判评审 |
| `brain_policy_path` | `data/brain_policy.json` | 选择策略持久化 |
| `evolution_auto_propose` | `true` | 负面反馈生成未执行提案 |
| `conversation_compress_threshold` | `40` | 对话压缩阈值 |
| `learning_auto_observe` | `true` | 提取事实句式候选 |
| `learning_auto_promote` | `false` | 知识默认禁止自动晋级 |
| `network_enabled` | `true` | 联网已开启 |
| `network_auto_research` | `true` | 缺资料时自动检索 |
| `network_auto_learn` | `true` | 网页转为待验证学习候选 |
| `network_auto_fetch_pages` | `3` | 每次研究最多抓取页面数 |
| `vision_model_path` | `checkpoints/Qwen2-VL-2B-Instruct` | 图像/视频理解模型 |
| `whisper_model_path` | `checkpoints/faster-whisper-small` | 语音识别模型，可切换 medium |
| `image_generation_model_path` | `checkpoints/stable-diffusion-v1-5` | 图像生成模型 |
| `tts_model_path` | `checkpoints/vits-melo-tts-zh_en` | 中文语音合成模型 |
| `network_fallback_to_local` | `true` | 网络失败回退本地 |
| `network_search_url` | `https://www.bing.com/search` | 检索入口 |
| `max_task_steps` | `12` | 工具调用上限 |
| `allowed_directories` | `["workspace"]` | 文件白名单 |

完整配置见 `configs/default.json`。多脑生成超时与工具任务超时是不同边界；本地后端不支持强制中断时，应减少 token 或升级可取消后端。

## 9. 测试验证范围

普通回归测试覆盖计算、记忆重启、文件安全、知识、规划、异常恢复、多脑并行、策略优化、候选学习和本地 HTTP 联网模拟。

本次另外完成了以下**真实模型测试**：

- 7B GGUF 两个文件大小及 SHA-256 与官方元数据完全一致。
- 在禁止 `socket.create_connection`/`socket.socket.connect` 时加载并生成中文。
- 默认 `main.py` 完成真实多脑中文回答、评分和选择。
- 自动研究 Python 3.13 特性并附官方来源，旧错误历史不会阻断重新检索。
- Qwen3 已完成本地生成、自然数学、完整歌词和自动研究，现为默认核心。
- Qwen2-VL 已完成真实图像与视频帧理解；超过 60 秒的 MP3/MP4 合成已验证。
- 中文 TTS、Whisper 转写、Stable Diffusion PNG、中文旁白 MP4 和长文本 map-reduce 均经过真实模型验证。
- 真实 7B 完成复合语义多步计划、工具依赖执行、结果综合和模型记忆摘要。
- 真实 7B 完成无关键词数学、跨轮重复与“它”的指代记忆。
- 语义 LoRA 候选完成独立留出评估并实际生成正确语义 JSON。
- 使用内置认知核心实际生成主歌/副歌歌词和分段中文文章。
- 5 条经验自动触发后台 LoRA 训练，独立留出评估改善，且兼容性门禁阻止不兼容晋级。
- Qwen2.5-0.5B 在 CUDA 上完成真实 LoRA 一步反向传播。
- 检查可训练参数数量、参数范数变化、基线与候选损失。
- 保存 `adapter_model.safetensors` 后，通过本地 Transformers 后端重新加载并推理。
- 真实 Bing 公网检索、跳转链接解码和来源展示。

真实模型测试默认不在日常回归中重复执行，避免反复加载大模型。手动执行：

```powershell
$env:LOCALAI_RUN_REAL_MODEL_TESTS="1"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.venv\Scripts\python.exe -m unittest tests.test_real_models -v
.venv\Scripts\python.exe -m unittest tests.test_real_multimodal -v
```

这些测试证明部署和训练链路可用，但不构成模型通用能力、事实可靠性或长期训练收益认证。文件符号链接测试在 Windows 无权限时条件跳过，目录联接越权另有测试。

## 10. 明确尚未实现

- 未实现无人监督的正式模型权重晋级；候选必须经过更完整评估和批准。
- GGUF 仍是推理格式；权重训练使用独立 HF 原始模型，不能直接对量化 GGUF 做反向传播。
- 未实现安全的自动生成代码沙箱、自动执行和核心代码自修改。
- 多脑来自同一模型时不是三个不同预训练模型，也不能保证集体判断正确。
- 未实现人类级语言理解、意识、通用人工智能或生物大脑仿真。
- 未实现可靠的任意事实验证、向量语义检索、强化学习和 GUI/Unity/HTTP 服务端。

当前已经真实完成的是内置认知核心、上下文语义预处理、大模型任务规划与结果综合、模型记忆摘要、本地模型部署、多脑推理、歌词/文章创作、联网/断网回退和持续候选 LoRA 参数优化；上述未实现项不会被包装为已经完成。语义预处理提高了自然表达和指代处理能力，但不等于完全理解任意语言，也不能保证每次路由都正确。
