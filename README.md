# EvoMind V4.0

EvoMind 是一个面向 **Windows x64、Python 3.12、PyCharm/Cursor** 的本地优先认知系统原型。它将本地大模型、并行认知模块、动态任务图、工具、记忆、知识、多模态专业模型和候选学习组合在一起。

当前版本完成了动态任务图、模块主动协作、有限失败反思、外部模型适配器、Artifact 成果管理、长任务进度显示及 CUDA 推理修复。完整研发纲领与未实现路线见 [docs/EVOMIND_V4_BLUEPRINT.md](docs/EVOMIND_V4_BLUEPRINT.md)。

> “内置模型”表示 EvoMind 自己管理本地模型生命周期和认知流程，不表示从零自研了 Qwen 架构或预训练权重。规则回退、关键词检索、记忆压缩和多脑提示都不等于训练了新的大语言模型。

## 1. 当前能力

### 已实现的运行能力

- 默认本地部署 **Qwen3.5-9B Q4_K_M GGUF**，不调用商业在线模型 API；保留 Qwen3-8B 与 Qwen2.5-7B 回退。
- 中文、英文输入；本地模型结合上下文、管理规则和证据进行语义预处理。
- 多脑独立候选、评分、选择与互补融合；短对话快速模式，复杂问题可请求深度评审。
- 动态任务图：依赖检查、依赖环拒绝、挂起/恢复、有限重试、结果传递。
- 独立只读步骤实际并行；有副作用的工具保持顺序执行。
- 统一工具注册、模块能力请求、启停控制、调用次数/失败率/耗时记录。
- 成功、失败、取消、超时状态；前向进展监控、循环上限和取消传播。
- 自研 EvoLite 轻量神经意图路由，按需加载主模型，减少小任务启动与内存开销。
- 长期 SQLite 记忆、短期会话、全量对话、压缩摘要、经验、评分及纠正。
- 本地 TXT/JSON/JSONL/Markdown 知识管理及来源展示。
- 联网检索可选；缺资料时可自动研究，失败回退本地知识与模型。
- 本地图像理解、视频抽帧理解、语音转写、PNG/MP3/MP4 生成；图片支持按模型限制自定义尺寸并回读校验。
- 本地 DOCX、PDF、XLSX、XLSM 读取与生成回读；旧 XLS 读取，扫描 PDF 可选本地视觉 OCR。
- 音乐节拍/频谱/调式候选分析、真实 CLAP 嵌入与风格候选，可选 Whisper 转写。
- 语音、神经音频后端和程序化配乐分离；自动模式在神经权重缺失时明确降级，不混淆为 TTS 或大模型音乐。
- 长代码按文件和签名契约生成，提供有效行数检查、真实依赖上下文、断点恢复和受限实际测试。
- 可选 LTX 原生短视频：真实时间维度帧、分场运动提示、上一段末帧条件与流式编码；保留分镜合成回退。
- 长文本分段与分层归并；长叙事和有声书共享剧本圣经与分场卡。
- 真实 LoRA 候选权重训练、保存、重载、独立留出评估及兼容性门禁。
- Artifact 成果 ID、血缘、版本、路径、来源、哈希和完整性检查。
- CLI 实时显示认知阶段、工具步骤、媒体子步骤、耗时和心跳。

### 必须诚实区分的边界

- 多脑通常是**同一模型的不同角色提示**，不是多个不同预训练大脑；单推理槽时请求会排队。
- `storyboard` 是分镜图像 + 末帧 img2img + 过渡帧 + 旁白合成；`native_ltx` 已验证本地原生短视频，但不等于专业长剧、原生音画一体或可靠人物一致性。
- 来源评分是启发式辅助，不是事实真值认证；联网内容先进入学习候选。
- Artifact 的 `verified` 仅表示文件存在且 SHA-256 一致，不表示语义、事实或艺术质量通过认证。
- 外部建议始终标记 `unverified`，不能直接获得工具、代码、权限或正式模型控制权。
- 小样本 LoRA 损失下降不等于通用能力提升，不允许自我评价直接决定正式晋级。

## 2. 安装与本地文件

### 2.1 Python 环境

在项目根目录执行（PowerShell）：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` 对规则与基础工具没有第三方包要求。当前完整本地模型环境已经安装所需依赖，不需要重复安装。原生视频使用 `diffusers==0.35.2`、`sentencepiece==0.2.0`；为兼容新版 LTX VAE，LoRA 依赖同步升级为 `peft==0.17.0`，并已真实验证候选训练与重载。

按需恢复依赖：

```powershell
# 可选 llama-cpp-python GGUF 后端
.venv\Scripts\python.exe -m pip install -r requirements-local-gguf.txt

# 真实 LoRA 训练
.venv\Scripts\python.exe -m pip install -r requirements-local-training.txt

# 多模态模型、Office 文档、音乐分析和媒体编码
.venv\Scripts\python.exe -m pip install -r requirements-local-multimodal.txt
```

这些安装命令可能访问包源，**程序运行不会自动执行它们**。离线机器应使用事先准备的 wheel 包：

```powershell
.venv\Scripts\python.exe -m pip install --no-index --find-links <本地wheel目录> -r requirements-local-training.txt
```

### 2.2 默认权重与后端

| 用途 | 本地路径 |
|---|---|
| 默认文本模型 | `checkpoints/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf` |
| Qwen3-8B 回退模型 | `checkpoints/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf` |
| 较旧 GGUF 回退模型 | `checkpoints/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` |
| 本地推理后端 | `checkpoints/llama-b12803/llama-server.exe` |
| LoRA 训练基础模型 | `checkpoints/Qwen2.5-0.5B-Instruct/` |
| 视觉理解 | `checkpoints/Qwen2-VL-2B-Instruct/` |
| 语音转写 | `checkpoints/faster-whisper-small/` |
| 图像生成 | `checkpoints/stable-diffusion-v1-5/` |
| 中文语音合成 | `checkpoints/vits-melo-tts-zh_en/` |
| 原生视频与 T5 编码器 | `checkpoints/LTX-Video/` |
| 音乐理解 CLAP | `checkpoints/clap-htsat-unfused/` |
| 代码项目与验证日志 | `workspace/code/`、`data/media/` |
| Word/PDF/Excel 成果 | `workspace/documents/` |

本轮候选专用权重的真实状态：**Qwen2.5-Coder-7B GGUF 尚未完整下载，继续回退现有 Qwen3.5 主模型；Stable Audio 与 PixArt 没有完整可用权重，未加载、未生成神经音乐或 PixArt 图片；RIFE 和 Real-ESRGAN 也未部署**。断点文件不等于模型权重，不能加载或冒充完成升级。下载失败记录见 `logs/coder_download.log`、`logs/model_candidates.log`。

默认 Qwen3.5-9B Q4_K_M 权重 SHA-256：

```text
03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8
```

基础权重来自 [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)，GGUF 量化文件来自 [Unsloth](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)，许可证为 Apache-2.0。它是社区量化版本，不冒充 Qwen 官方 GGUF。文件大小为 5,680,522,464 字节，已按发布文件表完成 SHA-256 校验。

权重来源、许可证和其他验证记录见 `checkpoints/manifest.json`。模型和运行时数据被 `.gitignore` 排除，复制项目时需要另外复制这些本地文件；程序不会自动下载。

默认后端只监听 `127.0.0.1` 的随机空闲端口，不使用在线账户、API 密钥或遥测。Windows 下会为子进程补充已安装 PyTorch/CUDA 的库搜索路径，不修改系统环境变量；没有 CUDA 时可使用 CPU，速度会明显下降。

### 2.3 已部署的 PyTorch CUDA 环境

当前环境为 `torch 2.6.0+cu124`，Python 3.12.10，RTX 4070 Laptop GPU，驱动支持 CUDA 12.8。`torch.cuda.is_available()` 已实际返回 `true`，GPU 矩阵运算及本地模型生成均已验证。

同一组 1024×1024 浮点矩阵微基准中，CPU 约 0.0433 秒、CUDA 约 0.0022 秒，约快 19.7 倍。该结果只代表本次小型计算，不能外推为所有任务的加速比。

GGUF 推理由 llama.cpp CUDA 后端完成，并不要求为了升级模型而重装 PyTorch。现有 PyTorch 继续用于 LoRA 训练，因此本次保留已验证环境，而不是盲目升级导致训练与多媒体依赖回归。

### 2.4 模型升级与回退

默认核心已升级为 **Qwen3.5-9B Q4_K_M**，使用 Gated DeltaNet 与注意力混合架构。它不是 EvoMind 自研的基础模型，也不是把多个模型融合成一个新权重文件。此次只升级文本主模型，现有 Qwen2-VL、Whisper、Stable Diffusion 和 TTS 链路没有冒充已升级为 Qwen3.5 多模态。

```powershell
# 显式使用新核心
.venv\Scripts\python.exe main.py --model qwen3_5_9b

# 回退到原有 Qwen3-8B，不删除任何旧权重
.venv\Scripts\python.exe main.py --model qwen3_8b
```

交互模式也可使用 `/model use qwen3_5_9b` 或 `/model use qwen3_8b`。切换会先卸载旧模型，候选失败时尝试恢复，避免新旧大模型同时占用有限的显存。

Qwen3.5 官方标称原生上下文为 262,144 tokens；当前实际配置仍为 16,384，配置上限为 40,960，**没有在本机部署 262K 满窗口**。

未直接采用以下更大模型的原因是本机资源与兼容性，而不是否认其能力：

| 模型 | 官方信息 | 本次决定 |
|---|---|---|
| [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 2.8T 总参数、104B 激活参数 | 远超本机资源，未下载、未部署 |
| [DeepSeek V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | 页面显示约 763B 参数 | 远超本机资源，未下载、未部署 |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 125B 参数及额外嵌入，面向 Qwen4 的实验架构 | 不当作 Qwen4 正式版，不作为本机默认模型 |

## 3. 直接运行

### PowerShell

```powershell
.venv\Scripts\python.exe main.py
.venv\Scripts\python.exe main.py --once "你好，请介绍一下自己"
.venv\Scripts\python.exe main.py --once "计算 2*(3+4)"
.venv\Scripts\python.exe main.py --once "生成纯音频，文本为：你好，EvoMind。保存为 workspace/media/speech.mp3"
.venv\Scripts\python.exe main.py --once "生成一首10秒的爵士配乐，使用程序化合成，保存为 workspace/media/jazz.mp3"
.venv\Scripts\python.exe main.py --once "分析音乐 workspace/media/jazz.mp3"
.venv\Scripts\python.exe main.py --once "生成一张1024乘576像素的蓝色小鸟图片，保存为 workspace/media/bird.png"
.venv\Scripts\python.exe main.py --once "创建 Word 文档，标题为项目报告，内容为本地生成，保存为 workspace/documents/report.docx"
.venv\Scripts\python.exe main.py --once "读取文档 workspace/documents/report.docx"
.venv\Scripts\python.exe main.py --once "请把五和六相加，然后记住结果"
.venv\Scripts\python.exe main.py --debug --once "写一首关于星空与希望的歌词，包含主歌和副歌"
.venv\Scripts\python.exe main.py --version
```

### Git Bash

```bash
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe main.py
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe main.py --once "计算 2*(3+4)"
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m unittest discover -s tests -q
```

### PyCharm / Cursor

1. 打开项目根目录 `D:\PY\Projects\LocalAI`。
2. 解释器选择 `.venv\Scripts\python.exe`。
3. 运行文件选择 `main.py`，工作目录设为项目根目录。
4. 默认直接运行即可；需要详细日志时在 Parameters 中添加 `--debug`。
5. 单次命令可添加 `--once "计算 2+3"`。

其他常用参数：

```text
--config configs/default.json   指定本地 JSON 配置
--yes                          确认本进程内的覆盖/删除提示
--model rule_based             临时使用规则回退，不加载大模型
--model local_transformers     使用本地 HF 模型
--model-path <路径>            显式指定模型路径
--adapter-path <路径>          显式指定 LoRA 候选，不代表批准晋级
--benchmark-context            实测上下文并保存配置；会修改当前配置文件
```

## 4. 长任务、进度与性能

### 4.1 实时进度

任务运行时显示：

```text
阶段 2/8：本地模型结合上下文理解语义
阶段 4/8：构建与校验动态任务图
阶段 5/8：本地模型创作与修订
编写并复核分场 1/4：……
以上一段末帧延续视觉分镜 2/4
[ 35.0s] 进行中：……
```

`--debug` 另外显示模块、语义、规划、候选评分和反思信息，不展示或伪造隐式思维链。`Ctrl+C` 请求取消；交互模式也可使用 `/stop`。

### 4.2 前向执行与循环治理

默认不再用任务总时长限制正常执行，而是监控可观察的前向进展：

| 配置 | 当前值 | 说明 |
|---|---:|---|
| `task_timeout_seconds` | `0` | 默认无任务总时限；大于 0 时才启用后备限制 |
| `step_timeout_seconds` | `0` | 默认无步骤总时限 |
| `brain_timeout_seconds` | `0` | 多脑不按总时长截断，依据模型流式进展 |
| `model_no_progress_timeout_seconds` | `120` | 本地流式请求无数据/无进展阈值，不是总生成时长 |
| `watchdog_stall_seconds` | `120` | 没有可观察前向进展时的处理阈值 |
| `max_cycle_repeats` | `2` | 同一工具、参数和错误重复达到上限后终止当前步骤 |
| `max_task_steps` | `12` | 工具调用次数上限，包含重试 |
| `max_reflection_attempts` | `1` | 一次有限安全策略重试 |
| `progress_interval_seconds` | `5` | 显示当前阶段和已用时间的间隔 |

模型流式内容、工具阶段、长文本分段、叙事分场和媒体分镜都会刷新进展。持续生成或持续处理可以超过原来的 30 秒、300 秒或 3600 秒，不再仅因总耗时终止。

检测到重复失败循环或无可观察停滞时，会结束当前步骤、跳过依赖失败结果的节点，并继续独立后续节点。原始失败仍保留，后续成功不会被用来伪造整个任务成功。依赖环在规划阶段直接拒绝。

这不是对所有程序“绝对判定死循环”的承诺。不透明第三方代码可能正在计算但没有发出进度，系统只能观察其外部行为。取消和停滞处理是协作式的：流式请求可中止，支持 `check_active()` 的工具在边界停止；对任意运行中的 Python 线程或原生调用，只能停止等待和调度，不能声称无损强杀。网络请求仍有独立的连接/无数据限制。

### 4.3 本轮定位到的实际瓶颈

此前 CUDA 运行库没有进入本地服务搜索路径，`--list-devices` 返回 `(none)`，生成主要落在 CPU。修复后实际识别 RTX 4070 Laptop GPU，生成期间显存约 6.35GB；一次真实离线请求的后端日志达到：

- 提示处理约 **1550.61 token/s**，此前 CPU 路径约 45～55 token/s。
- 文本生成约 **47.30 token/s**，此前 CPU 路径约 5～6 token/s。

同一“星空与希望”歌词任务的端到端对比：

- 原 Qwen3-8B CPU 路径：任务约 **272.3 秒**，含启动约 **281.6 秒**。
- 原 Qwen3-8B CUDA 路径：任务约 **54.2 秒**，含启动约 **59.3 秒**。
- 新 Qwen3.5-9B CUDA 路径：任务约 **39.1 秒**，含启动约 **44.3 秒**。
- 相比最初 CPU 路径，任务内约快 **7 倍**；生成歌词包含主歌、副歌等真实模型输出，没有使用预制答案。

同一中文提示、16K 上下文和 64-token 输出上限的直接对比中，原 8B 约 21.14 token/s，新 9B 约 34.31 token/s，本次约快 1.62 倍。自然语言“五和六相加并保存”均完成了模型两步规划、真实计算、记忆写入和复核，结果 11；原模型此前约 18.2 秒，新模型约 11.0 秒。

这些是本机、该次请求的日志，不是所有模型和提示的固定性能。`device_info` 显示真实设备枚举结果；WDDM 下进程级显存数值可能不可读取，不能据此伪造精确显存报告。

其他优化包括：严格数学表达式直接走安全计算器、简单意图避免重复规划、短对话单候选、语义/规划缓存、只读任务并行和长上下文压缩。原始记忆不会因提示压缩而删除。

### 4.4 EvoLite：自研轻量神经路由与按需加载

本项目已实现一个可训练、可保存、可加载的自研轻量神经架构，代码位于 `models/evolite.py` 与 `learning/evolite.py`。它不是对 Qwen 的重新命名，也不是通用生成式大语言模型。

```text
中英文词元及相邻词元对
  → 稳定的签名哈希特征（4096 维）
  → 特征投影与 LayerNorm
  → 轻量专家混合层
  → 有限意图分类
  → 置信度/间隔检查与确定性参数校验
  → 通过则快速执行，否则加载 Qwen3.5 主模型
```

本次实际验收结果：

| 指标 | 实测值 |
|---|---|
| 参数量 | 234,781 |
| 权重文件 | `checkpoints/evolite_router.pt`，948,397 字节 |
| SHA-256 | `91b4aded09c52e0b9f37fed93767d892448db82cee4bfc4cdbbf30c2f5caa10d` |
| 训练/独立测试样本 | 136 / 34 条 |
| 独立测试准确率 | 88.24% |
| 各类别宏平均召回率 | 75% |
| 平均单条路由推理 | 约 3.94ms |

当前只覆盖 `calculate`、`datetime`、`help`、`system_info`、`creative_lyrics`、`creative_article`、`dialogue`、`unknown` 八类。其他类别和不确定输入统一回退主模型；文件写入和记忆写入不会被 EvoLite 直接放行。部分类别只有 2 条测试样本，结果只是小型概念验证，不能外推为通用语言理解。

训练报告位于 `checkpoints/evolite_router.training.json`。早期未达标候选均保留为实验产物，没有启用；当前候选通过整体准确率、宏召回、留出损失及真实参数变化检查后才启用。部署采用 GPU 训练、CPU 轻量推理，不为极小请求强制承担 GPU 调度开销。

后续研究可输出到独立候选文件，不覆盖已验证权重：

```python
from pathlib import Path
from learning.evolite import EvoLiteTrainer
from models.evolite import EvoLiteSettings

scope = {
    "calculate", "datetime", "help", "system_info",
    "creative_lyrics", "creative_article", "dialogue", "unknown",
}
report = EvoLiteTrainer(
    EvoLiteSettings(checkpoint_path=Path("checkpoints/evolite_candidate.pt")),
    epochs=120,
    label_scope=scope,
).train("data/evolite_training.json")
print(report["status"], report["candidate_holdout_accuracy"], report["candidate_macro_recall"])
```

`label_scope` 将不支持的类别统一映射为 `unknown` 回退，不删除原测试用例。候选只有在准确率、宏召回和损失均达标且参数真实变化时才会标记为 `candidate_verified`；启用前仍需检查报告和回归测试。

默认配置：

```json
"evolite_enabled": true,
"lazy_main_model": true,
"fast_path_enabled": true
```

EvoLite 是辅助路由，Qwen3.5 仍是默认生成主模型。轻量任务不创建 `llama-server` 进程，只有需要语义理解、规划、创作或复杂回退时才加载 9B 权重。`ModelRegistry.create(name, load=False)` 支持只初始化不加载，后续由核心在需要时加载。

自研序列实验接口还保留因果局部卷积、位置编码和归一化循环状态；当前轻量部署关闭 `sequence_enabled`，避免在小数据上堆叠没有收益的复杂计算。它不等于已经自研了 Transformer、SSM 或基础大模型。

## 5. 常用交互

```text
计算 2*(3+4)
请把五和六相加，然后把这个结果保存到记忆里
查询记忆 计算结果
读取文件 example.txt
搜索文件 *.txt
写入文件 note.txt 内容 你好
查询知识 文件安全
写一首关于星空与希望的歌词，包含主歌和副歌
写剧本 工程师林岚在曙光城修复能源核心
生成有声书 工程师林岚在曙光城修复能源核心
生成图片 一座被星光照亮的未来城市
生成音频 你好，我是 EvoMind
生成视频 一座未来城市从夜晚逐渐迎来黎明
分析图片 文件 image.png
转写音频 文件 audio.mp3
长文总结 文件 document.txt
```

### CLI 管理命令

| 命令 | 作用 |
|---|---|
| `/help` | 查看自然语言指令和命令 |
| `/status` | 查看模型、模块、记忆、训练与网络状态 |
| `/model`、`/model use local_gguf` | 查看或切换模型 |
| `/debug on`、`/debug off` | 开关详细日志 |
| `/history [数量]`、`/memory [词]` | 查询历史与长期记忆 |
| `/conversation`、`/compress`、`/clear` | 对话查看、压缩、清空当前短期会话 |
| `/feedback 任务ID 评分 [评论]` | 保存评分，调整候选选择策略 |
| `/correct 任务ID 正确结果` | 保存纠正样本 |
| `/learn 陈述`、`/candidates` | 添加或查看待验证候选 |
| `/accept ID`、`/reject ID 原因`、`/reflect` | 人工晋级、拒绝、复检与反思 |
| `/thoughts`、`/derive 名称 模块1,模块2` | 查看或创建默认禁用的组合思考模块 |
| `/artifacts` | 查看成果血缘与版本 |
| `/verify_artifact ID [版本]` | 检查文件完整性 |
| `/adviser use_main` | 显式将当前本地生成模型注册为顾问 |
| `/external 目标` | 请求经批准的外部建议；默认无适配器 |
| `/optimize 样本.jsonl [步数]` | 真实训练隔离 LoRA 候选 |
| `/training`、`/train_now` | 查看或提交候选训练 |
| `/rollback_training` | 回滚已激活的兼容训练候选 |
| `/evolve 需求`、`/evolution` | 生成或查看**未执行**代码提案 |
| `/stop`、`/quit` | 请求停止或退出 |

## 6. 认知、学习与媒体

### 6.1 模型语义优先，确定性控制兜底

`perception/semantic.py` 使用本地模型理解上下文和指代；`planning/model_planner.py` 生成结构化计划；`decision/semantic_policy.py` 校验工具、必需参数和置信度。计算、文件权限和真实状态不交给模型想象。

语义 JSON 失败时允许一次严格修复；仍失败时，只有明确的单一媒体生成动作使用确定性回退，复合任务继续走多步规划。最终结果必须同时具有成功工具调用和授权目录内的对应非空文件，不能只凭“已生成”的文字声称完成。`duration` 会按分场数换算，明确引号中的 `narration` 直接传给语音模块，不再被忽略。

简单、已经明确校验的意图不必再做一次相同规划。复合任务仍可使用模型多步规划，后续步骤通过 `{{previous}}` 或 `{{step_id}}` 引用真实前置输出。

### 6.2 动态任务图与模块协作

`planning/task_graph.py` 支持节点、依赖、拓扑排序、依赖环检测、挂起、恢复和有限重试。执行器并行独立只读步骤，写入、记忆修改、媒体生成等副作用行为保持顺序。

`execution/module_bus.py` 的 `CapabilityRequest` 是模块主动请求协议。挂起某模块会同时阻止实际工具执行，不会出现“总线已禁用但执行器仍调用”的脱节。

### 6.3 记忆与学习不是同一件事

- **记忆更新**：保存对话、事实候选、任务和经验。
- **规则/策略更新**：调整模块组合、候选评分或选择策略，不是神经网络训练。
- **权重训练**：使用 PyTorch + PEFT 对 HF 基础模型做真实反向传播，输出隔离 LoRA 候选。
- **代码提案**：只生成待审查文本，不自动导入、执行或修改 EvoMind 源代码。

只有复核样本才进入后续候选训练。GGUF 是推理格式，不能直接对量化 GGUF 做反向传播；训练使用独立的 Qwen2.5-0.5B HF 原始权重。

### 6.4 长内容与媒体一致性

长文本采用分段理解和分层归并。长叙事先建立人物、地点、关系、时间线、动作和分场卡，再逐场生成、复核和终审；有声书复用同一正文。

视频使用共享视觉设定、上一段末帧和过渡帧保持连续性。这样可以减少突变，但不能保证复杂人物、空间关系或动作始终正确。当前 8GB 显存限制高质量长视频能力。

#### 原生短剧视频后端（本次新增）

`native_ltx` 使用本地 **LTX-Video 2B 0.9.8 distilled FP8** 权重，实际生成时间维度上的连续帧，不再只是把分镜图片拼接成视频。FP8 权重转换为 BF16 计算，不能宣称使用原生 FP8 加速内核。没有部署 LTX-2.5 大模型，也没有把 2B 原型描述为最新、最强的短剧模型。

- 本地文本模型先建立视觉设定和分场卡，再生成包含主体动作、镜头运动及结束状态的英文运动提示。
- 首帧直接生成与视频一致的横向尺寸；第二段起使用上一段真实生成的末帧作为条件。
- T5 逐层编码；源提示超过 128 tokens 时先由本地模型压缩，必要时明确记录前后段压缩，仍超限则拒绝，不静默截断；编码缓存位于 `data/embeddings/`。
- 使用官方配套 VAE 配置和固定 8 步蒸馏采样，最后 sigma 为 0；长片段启用 VAE 分块解码。
- 每个分场和最终 MP4 都逐帧编码、独立解码验证，不再把整部视频的 RGB 帧全部放进内存。
- 卸载时移除 Diffusers 钩子、同步 GPU 并清理缓存；真实交接中 LTX 卸载后约 418MiB，随后文本主模型恢复成功。按需加载时不再提前重启文本模型。
- 旁白与音效仍由本地 TTS/程序化模块生成，不是原生音画一体或唇形同步。旁白更长时会延长末帧。
- 帧数必须是 `8n+1`；默认 768×448、8fps，分场数量与帧数按总时长计算。时长按帧量化，实际输出以工具报告为准。
- 本后端固定 8 步采样，不支持的步数会明确报错，不擅自更换采样轨迹。

真实两段测试成果为 `workspace/media/native_drama_validation.mp4`：2.25 秒、18 帧，第二段末帧条件的边界像素 SSIM 为 0.9923，最近复测约 71.44 秒。指标只说明画面变化和像素连续性，**不是人物身份、剧情、动作或艺术质量认证**。抽帧已检查到连续的球场和角色；角色数量与细节仍受首帧及小模型能力限制。

中文自然指令端到端验证成果为 `workspace/media/native_agent_demo/generated_video.mp4`：2.25 秒、两个分镜、H.264/AAC；明确“加油”旁白约 0.653 秒，没有额外延长。任务 `b54fb6b4af6d` 的工具调用、真实文件门禁、重启后历史读取及两个 Artifact 的 SHA-256 校验均通过。画面仍可能出现角色数量、外观和动作误差，不能称为专业短剧或完全满足所有提示约束。

当前默认配置启用原生后端；需要调整时可修改：

```json
"native_video_enabled": true,
"video_generation_backend": "native_ltx",
"native_offload_mode": "sequential",
"native_width": 512,
"native_height": 320,
"native_num_frames": 9,
"native_frame_rate": 8,
"native_inference_steps": 8
```

需要原有链路时显式将工具参数或配置中的 `backend`/`video_generation_backend` 设为 `storyboard`。原生后端未启用或权重不完整时会明确报错，不会把分镜结果冒充原生视频。

模型许可以实际权重内嵌的 **LTXV Open Weights License 0.X（2025-04-15）** 为准，包含使用限制及特定大型商业实体的单独许可要求，完整文本在 `checkpoints/LTX-Video/ltxv-2b-0.9.8-distilled-fp8.license.txt`。V7.0 方案的分层实现对照见 `docs/EVOMIND_V4_BLUEPRINT.md`。

### 6.5 自研多模态专业模型与项目内存储

媒体链路采用**自研专业小模型分工 + 本地基础生成后端**，而不是在现有数据与 8GB 显存条件下假装从零训练完整的扩散、语音和视频基础模型。后者目前没有证明是更优方案。

| 自研模块 | 实际职责 | 权重与验收范围 |
|---|---|---|
| `shot_planner.pt` | 镜头类型与构图指导 | 约 23.5 万参数；独立文本测试约 85.71%，不是图像生成模型 |
| `prosody_planner.pt` | 平静/欢快两类语音韵律与回退 | 约 23.5 万参数；独立文本测试约 86.67%，不是语音波形生成模型 |
| `transition_planner.pt` | 相邻分镜的延续、重生成或切换决策 | 2406 参数；合成几何图像对测试 100%，不证明自然视频质量 |

这些模块位于 `checkpoints/evomind_media/`，分别由 `learning/evolite.py` 和 `learning/media.py` 真实训练。低置信度或不支持的类型使用原有主模型规划或确定性回退。完整失败候选不会启用，也不会因为训练完成就自动替换主模型。

`MediaStudio` 统一协调本地 Stable Diffusion、LTX、MeloTTS、Whisper、视觉模型、主语言模型和上述专业模块，按需调度单个重型专业模型以控制显存占用。`SoundtrackComposer` 另外提供可审计的程序化伴奏与音效，输出真实音频采样，但不声称具备自然录音、真实动物声纹或神经网络音乐模型的质量。

#### 截图中的分镜 JSON 问题

已修复：

- 保留原始 `Expecting ',' delimiter` 解析错误及 `storyboard_parse` 阶段，不再只显示 `INVALID_ARGUMENT`。
- `MEDIA_JSON_INVALID`、参数错误和权限错误不再进行相同的昂贵重试；其他重复失败保留直接原因。
- 支持 `imagePrompt`、`visual_prompt`、`voiceover` 等常见别名、数组/对象形式及分镜卡补齐。
- 回退分镜会明确写入 `planner_fallback` 和 `planning_warnings`，不补造复杂剧情。
- 原始模型输出保存在 `data/media/<任务ID>/storyboard.json`，便于定位实际格式错误。
- “生成一个视频”不会覆盖 `description` 中的具体创意；“30秒短视频”会转换为两个 15 秒分镜，而不是固定约 8 秒。

#### 项目内存储位置

| 内容 | 默认位置 |
|---|---|
| 长期记忆 | `data/agent.db` |
| 完整对话与压缩摘要 | `data/conversation.db` |
| 任务、反馈与经验 | `data/experience.db` |
| 学习候选与反思 | `data/learning.db` |
| 热/温/冷上下文 | `data/tiered_context.db` |
| Artifact 成果记录 | `data/artifacts.db` |
| 默认图像/音频/视频成果 | `workspace/media/` |
| 分镜图片、分场 MP4、旁白、混合音轨 | `workspace/media/<成果名>/` |
| 原生视频与 T5 权重 | `checkpoints/LTX-Video/` |
| T5 提示嵌入缓存 | `data/embeddings/` |
| 原始模型输出与解析诊断 | `data/media/<任务ID>/` |
| 编码临时文件 | `data/tmp/` |
| Hugging Face 本地缓存 | `data/hf_home/` |
| 自研专业模型权重 | `checkpoints/evomind_media/` |
| 运行日志 | `logs/` |

配置项为 `media_output_directory`、`media_data_directory`、`media_temp_directory`、`media_self_models_directory`。这些路径必须位于项目根目录内，否则配置校验会警告并恢复默认值。原生视频使用 `native_model_path` 和 `native_embeddings_directory`，同样限制在项目内。`media_keep_raw_outputs=false` 可关闭原始模型输出留存；关闭不影响正常成果和数据库。

程序将 Hugging Face、Xet 缓存固定到 `data/hf_home/`，并设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，禁止运行时自动下载模型。可选网页检索由独立网络工具控制，不会借联网模式自动下载权重或上传本地模型。

只有任务实际成功时才会存在对应成果文件，不会因为用户要求生成或模型声称生成就自动存在。可通过 `/artifacts` 查看已登记成果，通过 `/verify_artifact 成果ID` 检查文件哈希。

本次已用截图同主题进行真实验证：`workspace/media/generated_video.mp4` 为约 30.04 秒的 H.264/AAC MP4，包含两张卡通鸟类分镜、旁白、程序化爵士伴奏与合成音效。原始分镜位于 `data/media/f8d98315278b/storyboard.json`，任务历史与 Artifact 哈希均已验证。画面仍具有 Stable Diffusion 的风格局限，不能宣称与特定 3D 动画工作室风格完全一致，也不能把合成短促音效当作真实动物录音。

### 6.5 长代码工程生成与实际验证

`coding/writer.py` 不再把一段“代码已完成”的文字当成项目交付。当前 Python 项目链路包括：

- 项目计划、文件职责、公共接口和完整函数签名契约。
- 分文件、分段生成；完成检查、一次有界定稿和一次语法修复。
- 后续文件读取**真实已生成依赖源码**，不得重复定义依赖中的核心类。
- 公共接口存在性、Python AST、跨文件重复类检查。
- `min_lines` 按有效 Python 代码行计算，排除空行、纯注释和文档字符串，不用重复代码凑数。
- `resume=true` 从 `code_project.json` 恢复，只复用 SHA-256 一致且通过检查的文件；`regenerate=["cli.py"]` 可显式局部重生成。
- 真实测试失败后最多一轮修复；不能删除测试、减少断言或用 `assert True` 伪造通过。

`coding/validation.py` 和 `coding/validation_runner.py` 使用固定 Python 入口而非 Shell，先检查依赖，再运行 CLI 冒烟测试和 `unittest`。验证进程禁止网络、任意子进程、动态代码执行和项目内临时目录外写入，环境变量经过精简，临时文件位于 `data/tmp`。这是**受限验证器，不是完整操作系统沙箱**；不能据此承诺可安全执行任意不可信代码。

配置：

```json
"code_execute_tests": true,
"code_validation_no_progress_seconds": 60.0,
"code_output_directory": "workspace/code",
"code_chunk_max_tokens": 1024
```

`code_execute_tests=false` 只做静态检查，此时结果明确为 `execution=not_run`，不能声称测试通过。`code_validation_no_progress_seconds` 是测试**没有输出进展**时的停止阈值，不是整个代码任务的总时间上限。测试输出会进入实时进度，日志保存在项目的 `validation_smoke.log`、`validation_tests.log`。模型原始输出、修复前文件和清单位于 `data/media/<任务ID>/` 与 `workspace/code/<项目>/code_project.json`。

第一版完整生成器只开放有验证器的 Python 标准库项目，不自动安装依赖，不允许生成项目获得 EvoMind 正式源代码、网络或任意系统命令权限。代码质量仍需人工评审和针对真实需求的独立验收。

**真实代码样例**：`workspace/code/todo_real_v20/` 由现有 Qwen3.5 主模型生成 5 个文件，共 452 行，其中 302 行有效代码。模型生成的 12 个测试通过，随后新增的独立 `tests/test_acceptance.py` 也通过了真实 CRUD、JSON 重载、CLI 参数映射和 `main()` 添加/完成/删除验收，合计 **15 项通过**。报告见 `data/media/code_real_v20_acceptance.json`。这证明该样例可运行，不证明任意专业软件都能一次正确生成。此前的 `todo_real_v19` 在独立 CLI 验证中失败，已标记为 `validation_failed`，不冒充成功项目。

### 6.6 Office 文档、语音与音乐

- `document_read` / `document_write`：真实读取、生成并回读 DOCX、PDF、XLSX、XLSM；XLS 使用 `xlrd` 读取。支持标题、段落和表格，Excel 公式样式文本按字符串保护，不重新计算公式。加密 PDF、复杂宏、修订记录和原版排版不是当前完整支持范围。
- 扫描 PDF 可通过 `pypdfium2` 渲染并调用本地视觉模型。普通文本 PDF 使用 `pypdf`；OCR 接口已测试，但本轮没有完成真实扫描件 OCR 准确率验收。
- `audio_generate` 是文本朗读/TTS；`music_analyze` 是音乐理解；`music_generate` 是配乐生成，三者不再混用。
- `MusicAnalyzer` 提供节拍、onset、RMS、频谱、调式候选和本地 CLAP 嵌入。CLAP 风格/情绪是零样本相似度候选，不是确定分类或真实类别概率；嵌入保存于 `data/embeddings/`。
- `music_generate` 的 `backend=neural` 只接受完整本地 Stable Audio 权重，缺失时明确报错；`backend=procedural` 生成实际可听的程序化音符；`auto` 在权重缺失时明确标记降级为程序化配乐。神经后端接口参照 [Diffusers Stable Audio](https://huggingface.co/docs/diffusers/api/pipelines/stable_audio)，**当前尚未完成权重部署和真实神经音乐验收**。
- 图片宽高按 Diffusers 实际管线要求对齐到 8，SD1.5 当前限制单边 256–1536、总像素不超过 786432；超过约 40 万像素时启用模型 CPU 卸载。生成后重新解码检查尺寸，不把后处理放大冒充原生高分辨率生成。

示例：

```text
生成纯音频，文本为：你好，EvoMind。保存为 workspace/media/speech.mp3
生成一首10秒的轻快爵士配乐，使用程序化合成，保存为 workspace/media/jazz.mp3
分析音乐 workspace/media/jazz.mp3
生成一张1024乘576像素的小鸟图片，保存为 workspace/media/bird.png
创建 PDF 文档，标题为报告，内容为本地生成，保存为 workspace/documents/report.pdf
读取文档 workspace/documents/report.pdf
```

### 6.7 本轮真实媒体验收

以下不是模拟结果，文件、日志和回读报告均保存在项目内：

| 项目 | 实际结果 | 证据与限制 |
|---|---|---|
| 指定路径纯语音 | 成功生成 MP3，约 1.54 秒，解码非静音 | `workspace/media/verified_speech.mp3` |
| 程序化配乐 | 成功生成真实 MP3，非 TTS、非神经音乐 | `workspace/media/verified_music.mp3` |
| 自定义图像 | 原生生成并回读为 **1024×576 PNG** | `workspace/media/verified_custom.png`；画面出现额外小鸟，语义/艺术质量仍需复核 |
| 音乐理解 | 完整 Agent 调用本地 CLAP，返回 512 维嵌入及候选 | 任务 `5fb6bb6a25f3`；候选不是确定分类 |
| Office | 自然语言 DOCX 创建/读取成功；PDF/XLSX 真实工具生成与回读通过 | `workspace/documents/verified.docx` 及 `tests/test_v17_documents_music.py` |
| 原生视频 | 两个 LTX 分场、18 帧、512×320、8 fps、约 2.30 秒，H.264/AAC | `workspace/media/verified_sync.mp4`；第二段使用上一段末帧 |
| 四分场长分镜与断点恢复 | 84 个原生帧、768×448、8 fps、10.5 秒，后处理输出 24 fps | `workspace/media/quality_dance_complete_10s.mp4`；有人物动作，但存在服装漂移与细节模糊，需人工复核 |
| 音画时间轴 | 旁白只在第一段出现，未截断；第二段解码 RMS 为 0；源语音相关性约 0.9994 | `verified_sync.drama.json`、`data/media/artifact_validation_v20.json`；不代表全片语义质量 |

本轮补充真实任务：完整 Agent 视频任务 `f336c42606ce` 成功，包含 4 个分场、84 个原生帧，最终为 252 帧/24fps、10.5 秒；纯音频任务 `e317e171442d` 成功，MP3 约 1.097 秒、44.1kHz 单声道、RMS 约 0.080。独立文件与 Artifact 哈希报告见 `data/media/quality_delivery_validation.json`，完整视频日志见 `logs/quality_dance_complete_10s_v7.log`。部分末帧视觉模型输出存在人数结论冲突，已保留为人工复核项，原文在 `data/media/f336c42606ce/subject_validation.json`。

媒体验收只证明指定样例的文件真实性、解码、时间轴和部分客观指标。画面构图、主体数量、动作自然度和商业级视听质量**没有通过认证**。神经音乐、PixArt、RIFE、Real-ESRGAN 的缺失能力不以程序化或已有模型结果冒充。

### 6.8 时长、人物与音频质量改进

- 视频时长在策略和工具两层统一解析，支持 `10`、`10s`、`10秒`、`10秒左右` 及分钟单位，拒绝布尔值、非有限数和无法识别的文本。舞蹈等复杂动作自动采用较短分场，并按 LTX 的 `8n+1` 帧约束分配，尽量接近总时长。
- 人物提示显式识别美女、人物和舞蹈，避免把人物误加入负面提示。舞蹈采用全身舞台构图、可见双脚、自然肢体与非暴露服装；首帧默认 24 步采样、768×448。首帧和末帧支持本地视觉主体检查，失败时最多换种子重试一次。该检查不证明审美、动作自然度或商业级质量。
- 视觉模型同时返回肯定与否定人数结论时标记 `review`，不再把 `one person, no person, ...` 直接当成主体缺失。明确的缺失仍判失败且不自动重跑整项任务。原始复核文本保存在 `data/media/<任务ID>/subject_validation.json`，不确定结果需人工检查。
- 原生视频默认 `native_width=768`、`native_height=448`、`native_frame_rate=8`；`video_output_fps=24` 使用 **FFmpeg 运动补偿插帧**，不是 RIFE。插帧保持原时长并复制音轨，不增加语义细节。`video_output_fps=0` 或 `video_interpolation_backend="none"` 可关闭。
- 故事板不再强制缩成 640×480；MP4 使用 CRF 18，AAC 音轨提高到 192k。音频按自然语义分段，保留标点停顿，去除末尾多余静音，并做保守响度归一化；空采样、非有限采样和静音不再交付为有效 MP3。
- 没有明确旁白时不再朗读整段生成指令。语音内容会剥离生成命令和保存路径，保留用户正文。程序化音乐增加旋律、和声、低音和节奏，并提供古风音色模式；仍不是神经音乐、真实乐器录音或商业级音乐制作。
- 分镜使用本地 JSON 输出约束和一次有界修复，原始与修复输出分别保存。运动提示在 T5 编码前检查 128 token 上限，优先由本地模型压缩，必要时明确记录前后段压缩，不静默丢弃人物和动作约束。
- 原生 LTX 默认读取原始 FP8 权重并转为 BF16 计算。Transformer 与 VAE 先在 CPU 流式装载，再通过顺序卸载逐个子模块参与 GPU 计算，避免预载 VAE 的显存占用和混合精度加载异常；不声称原生 FP8 加速。另存的 FP16 转换文件是未启用的实验产物，不是训练得到的新模型。
- `path`、`save_path`、`output_path`、`destination` 等常见保存路径别名会统一归一化，也能从原始指令恢复路径。最终结果会核对实际文件路径，写错默认位置不再视为完成。
- 视觉权重通过 `SafeTensorFile` 分片、逐张量读取，避开发生原生崩溃的 `safetensors.load_file` 内存映射路径；按可用显存选择设备，并统一共享权重和缓冲区。专业视觉模型退出时释放对象引用并同步清理 CUDA 缓存，之后才允许文本主模型重新加载。
- 本地文本模型按剩余显存限制 GPU 层数，CUDA 分配失败时逐层降级并重启，最终才使用明确记录日志和状态的 CPU 回退。连接中断保留本地退出码与后端日志，不冒充互联网故障，也不冒充 GPU 加速。
- Agent 启动不再无意义地预加载 PyTorch；GPU 空闲显存优先通过本地 `nvidia-smi` 检查。媒体规划临时使用独立的小上下文/GPU 层数预算，模型卸载后恢复主对话配置；主模型的 `local_context_size` 不被永久改小。
- 本地服务日志按进程隔离，每次重启只读取本次启动后的内容。工具异常进入本地任务日志；未分类 `EXECUTION_ERROR` 不再自动重跑整个媒体任务，明确的临时错误仍可有界重试。
- 长运动提示在进入视频专业后端前完成准备和必要压缩，后端复用准备结果，不在模型卸载期间临时重启文本模型。所有分场先完成 T5 编码并将缓存写入 `data/embeddings/`，再装载 LTX 权重，避免大型词嵌入与完整视频权重同时占用内存。
- VAE 空间分块采用 320×320、stride 256，逐块上报完成进度，降低单次 float32 归一化的分配峰值。视频解码结果每 4 帧一组转换为 uint8，保留 Diffusers 去归一化过程，避免整段 float32 拼接产生额外大内存。分场支持断点复用：只有计划完全一致且已有 MP4 的帧数、尺寸、帧率和编码检查通过才复用；变化或损坏的片段重新生成。

### 6.9 多帧证据复核、连续性与 GPU 编码加速

本轮针对 `f60c3b99e894` 的 `scene_4` 误判做了真实修复与升级：

- 视觉复核由单个末帧改为同场景首、中、末三帧。全部采样证据都未确认主体才判失败；帧间结论冲突保留 `review` 和原始文本，不把视觉模型的一句话当成绝对事实。
- 动物词改为英文单词边界匹配，`then` 不再被误判为 `hen`；否定表达先识别，再从正面证据中排除，`There are no visible chickens` 不再被误判为存在鸡。
- `SpecialistModelHub` 在同一批任务中复用已加载的同一专业模型，不同专业模型仍禁止并发加载。原任务四段视频重放均确认一名人物，实际 `model_load_calls=1`、`reused_active_calls=4`，报告为 `data/media/f60c3b99e894/multiframe_validation.json`。
- 默认舞蹈分场目标缩短到约 2 秒，最长/最短分场帧数均衡调整，保留 `8n+1` 约束和总时长预算。后续分场明确继承上一帧的人物身份、外观、服装、颜色和场景。
- `QwenVisionAnalyzer` 保留现有 Qwen2-VL，并增加本地 Qwen2.5-VL `from_config` 适配接口；没有下载或声称训练新的基础权重。
- `native_text_encoder_device=auto` 在至少 3GiB 可用显存时逐层执行 GPU T5 编码，权重按存储精度直接传入 GPU，再转换为 float32；不足或分配失败时明确回退 CPU。CPU/GPU 磁盘缓存均保存到项目内，运行时更换缓存目录也会自动创建。

真实结果：

| 验证 | 结果与证据 |
|---|---|
| 改进版完整 Agent 任务 `d85ae96bb0ac` | `workspace/media/ancient_dance_improved.mp4`：5 分场、77 个原生帧、768×448、9.625 秒，最终 231 帧/24fps；Artifact 哈希通过 |
| 人物与服装 | 相比原任务，服装与人物连续性改善；仍有文字状伪影、面部细节和动作自然度限制，不是商业级画质 |
| T5 冷缓存编码 | 同一 24 层提示，CPU 39.547 秒、GPU 22.031 秒，约 **1.795 倍**加速；最大绝对差 `9.298e-06`，数值一致性通过，见 `data/media/t5_device_benchmark_v2.json` |
| GPU 与 LTX 联合调用 | `workspace/media/t5_gpu_smoke.mp4`：17 帧、2.125 秒；GPU 编码、LTX 推理、模型释放与多帧复核通过，见 `data/media/t5_gpu_pipeline_validation.json` |

这些数值是当前设备、单个提示、独立冷缓存下的实测，不承诺所有任务获得相同加速。没有将接口适配描述为模型权重升级，也没有将图像或视频样例描述为专业质量认证。完整汇总见 `data/media/scene_upgrade_validation.json`。

### 6.10 默认像素风与可编辑音频生产链

默认图像和视频不再以写实风为目标。`media_style=pixel_art` 同时约束生成提示与后处理：降采样、有限调色板、最近邻放大，真实形成大色块。默认 24 色、约 4 像素块，保留用户指定的输出尺寸；`media_style=natural` 可关闭像素化。像素视频用最近邻帧率转换，避免运动补偿把色块混成平滑渐变。人物数量仍进行复核，像素风不等于跳过主体检查。

纯音乐采用 **分轨谱子 → 合成乐器 → 独立声轨 → 混音**：

- `multimodal/score_music.py` 生成旋律、和声、低音和节奏的 `evomind-score-v1` JSON，以及各乐器的独立 WAV 和立体声 MP3。
- 乐器包括拨弦、铃声、铺底、低音、主旋律、键盘与合成打击乐；音色和谱子可编辑，不是自然乐器采样。
- `SoundtrackComposer` 在视频需要配乐时复用同一分轨合成路径，不把合成音效描述为真实录音。

人声区分朗读与唱歌：

| 目标 | 当前采用方案 | 选择依据与边界 |
|---|---|---|
| 文本朗读 | 本地 MeloTTS 神经语音模型 | 当前最自然的可用本地方案，不做音高重塑 |
| 纯音乐 | 可编辑分轨谱与合成乐器 | Stable Audio 权重未完整部署；此路径可控、可离线复现，纯模型后端保留给完整本地权重 |
| 唱歌 | 歌词 → TTS → 音高/时间重塑 → 合成乐器 | 没有专用神经歌声权重；不是纯歌声模型，也不证明其音质优于专用模型 |

`TextToSongProducer` 优先选择调内最接近原语音音高的音符，保存歌词、估计原音高、目标音高、调整量和独立人声。最终同时保留人声 MP3、乐器 WAV、谱子和混音 MP3。新增 `song_generate` 工具；`music_generate` 仍负责纯器乐，`audio_generate` 仍负责普通朗读。

真实验收：

- `workspace/media/pixel_dancer_v2.png`：768×448、严格 24 色，任务 `059cfceaffe8` 成功。
- `workspace/media/pixel_dance.mp4`：17 个原生帧、51 帧/24fps、2.125 秒，任务 `280846309f05` 成功；未请求音轨，输出为静音视频。
- `workspace/media/score_guofeng.mp3`：4 个分轨及 `score.json`，立体声、约 4.049 秒，任务 `63da8d077847` 成功。
- `workspace/media/hybrid_song_v2.mp3`：真实 TTS、歌词、独立人声和伴奏，任务 `9155ae4781a9` 成功；音高调整约 `+0.662` 半音，而不是首版的约 `-8.187` 半音。

这些成果和 Artifact 哈希见 `data/media/pixel_audio_delivery.json`。像素构图仍可能出现裁切、人体形态误差，合成音色和人声仍有人工感；不把方案选择或文件生成成功描述为商业级视听质量。

### 6.11 灵活输入与按任务画风

图片和视频支持省略非必要参数，不再因为模型返回 `null` 或空字符串直接失败：

- 省略保存路径时分别使用 `generated_image.png`、`generated_video.mp4` 等工具默认文件；显式指定的非法路径仍按权限规则拒绝。
- 省略视频时长时采用默认分场与帧率；空时长、空分镜数、空帧率、空采样步数也按默认值处理。明确给出的非法布尔值、非有限数或超范围数值仍拒绝。
- 时长支持 `10s`、`10秒`、`十秒左右`、`ten seconds`、`1分30秒`、`两分钟`、`a minute`、`half a minute` 等常用形式。
- `画一只…`、`绘制…`、`draw …` 可进入图像生成，不会与视频、音乐或代码意图混用。
- 画风按单条任务生效：默认沿用 `media_style`，输入中的 `style` 或画风描述优先。支持 `pixel_art`、`natural`、`watercolor`、`ink wash`、`oil painting`、`anime`、`cartoon`、`cyberpunk`、`sketch`、`low poly` 及简短自定义文本。
- 明确 `写实`、`自然` 或 `natural` 时不进行像素量化；明确 `像素风`、`大色块` 时使用像素化。`不要像素风` 也会关闭像素化。
- 每个任务的图像、首帧、原生视频帧和插帧都使用同一个 `style_name`，结束后恢复默认配置，不污染下一次请求。像素风使用最近邻帧，其他画风允许运动补偿插帧。

真实验证：任务 `30c41b048a0f` 在没有保存路径时生成 `workspace/media/flexible_validation/generated_image.png`，为未量化的写实头像；任务 `c5cab0cd83de` 在没有时长和路径时生成 `workspace/media/flexible_validation/generated_video.mp4`，默认 2 个分场、2.25 秒。原“文件路径不能为空”和“视频总时长不能为 null”的错误路径已覆盖测试。

验证报告见 `data/media/flexible_media_validation.json`。输入灵活性不等于任意文字都能准确生成，也不改变本地模型的构图与语义上限；无法识别的意图仍应澄清，不能编造文件。

## 7. 联网与外部顾问

当前 `configs/default.json` 开启联网检索，但核心模型、本地文件、记忆、计算和已安装媒体模型不依赖公网。`SafeWebClient` 提供域名/端口/协议限制、超时、大小限制和内网地址防护；具体可用网站仍取决于网络环境与目标站点。

网络失败会记录真实错误并尝试本地回退，不伪造搜索结果。本地已有明确对应实体的资料时避免无必要检索；网页还要通过关键实体与文本相关性检查，被拒绝的来源只进入诊断记录，不进入回答依据或学习候选。自动研究只把通过检查的网页转为学习候选，保留来源，不把一致意见当作正确性证明。

完全离线运行可将配置改为：

```json
"network_enabled": false,
"network_auto_research": false,
"network_auto_learn": false
```

外部顾问默认**没有适配器**。通过 `LocalGenerativeAdapter` 注册本地模型后，调用仍需批准，限制上下文、token 和时间预算，成功/失败都记录到 `data/external_calls.jsonl`。默认未实现远程商业模型适配器，也没有自动上传私人数据。

## 8. Artifact 成果管理

`artifacts/store.py` 使用 `data/artifacts.db` 保存文件血缘、版本、哈希、来源工具、任务、参数和状态。每次同路径生成递增版本，可读取历史记录；不会擅自覆盖旧数据库记录。

```python
latest = agent.artifacts.get(artifact_id)
check = agent.artifacts.verify(artifact_id)
history = agent.artifacts.list(kind="mp4", limit=20)
```

完整性检查不代表内容质量检查。当前尚未实现 GUI 预览、一键覆盖回滚和完整依赖重生成界面。

## 9. 扩展方式

### 9.1 新工具

实现 `BaseTool`，返回统一 `ToolResult`，注册即可；执行器下一次任务会同步模块描述，无需修改核心循环。

```python
from agent.types import ToolResult
from tools.base import BaseTool

class EchoTool(BaseTool):
    name = "echo"
    description = "返回经过检查的文本"

    def execute(self, arguments, context):
        text = self.required_string(arguments, "text")
        context.check_active()
        return ToolResult.ok({"formatted": text})

agent.tools.register(EchoTool())
```

长工具应在分块边界调用 `context.check_active()`，并通过 `context.notify("真实子步骤")` 报告进度。文件工具必须复用 `PathPolicy`，不能自行绕过白名单。

### 9.2 新模型

`models/base.py` 提供 `BaseModel` 生命周期与 `ModelRegistry`；生成模型实现 `BaseGenerativeModel.generate()`。使用 `agent.models.register(name, factory)` 和 `agent.switch_model(name)` 切换，核心不依赖某一网络架构。

GGUF、HF、规则回退和本地回环服务是不同适配器。自研 Transformer、RNN、SSM 或其他网络可在相同接口下注册，但训练、保存、加载和推理必须真实实现。

### 9.3 新认知模块与外部适配器

- 使用 `CognitiveModule` 声明能力、版本、资源成本和处理函数，再由 `CognitiveModuleBus` 调度。
- 使用 `ThoughtModule` 扩展并行分析；组合模块默认禁用，需评估后启用。
- 使用 `ExternalModelAdapter` 接入受控外部能力，经过 `ExternalGateway` 的审批、预算和日志。
- 未来 GUI、Unity 或本地 HTTP 服务可复用 `LocalAgent.run(..., on_progress=...)` 和 `interfaces/base.py`，不应复制认知逻辑。

## 10. 项目结构与职责

```text
agent/                 核心认知循环、进度事件、模型资源协调
  core.py              感知→理解→规划→执行→复核→记忆/反思
  cognition.py         EvoMind 内置对话与创作核心
models/                模型接口、规则回退、GGUF/HF/本地服务适配器
  evolite.py           自研轻量神经路由、特征提取、权重保存与加载
coding/                长代码契约、分段生成、断点恢复及受限实际验证
documents/             DOCX/PDF/Excel 结构化读取、生成与回读
perception/            输入清洗拆分、上下文语义预处理
planning/              顺序规划、模型规划、动态任务图
decision/              决策、参数规范、置信度和安全策略
execution/             任务图调度、并行只读执行、模块能力总线
  watchdog.py          前向进展、无可观察停滞及恢复监控
evaluation/            确定性状态评估与模型结果综合
reasoning/             并行分析、多脑评审、创作、思考模块注册
memory/                短期、长期、全量对话及压缩摘要
knowledge/             本地知识 CRUD、导入和检索
learning/              经验、反馈、候选学习、反思、LoRA 与晋级门禁
  evolite.py           EvoLite 真实训练、独立留出评估和推理基准
  media.py             基于真实帧间指标的连续性模型训练与评估
network/               安全联网、来源评估、外部模型网关
research/              缺资料时的自动检索、证据注入和候选学习
multimodal/            视觉、语音、媒体生成、长文、叙事与连续性
  coordinator.py       镜头、韵律、连续性专业模型协调与安全回退
  prompt.py            分镜 JSON、运动提示、别名兼容和明确回退
  drama.py             短剧分场协议、真实末帧条件、运动指标与成果记录
  native_video.py      LTX 加载、真实推理、设备调度与显存释放
  streaming_text.py    T5 逐层编码、长度检查与项目内嵌入缓存
  ltx_scheduler.py     检查点声明的固定蒸馏采样轨迹
  safetensors_io.py    不依赖 mmap/pickle 的独立张量区间读取
  soundtrack.py        程序化伴奏与合成音效，不冒充自然录音
  music.py             声学特征、CLAP 音乐理解和本地嵌入
  music_generation.py  可选本地 Stable Audio 神经音频适配器
  timeline.py          按真实分场起点混合语音、配乐与视频时间轴
contexts/              热/温/冷上下文、CPU 缓存和 SQLite 冷存储
artifacts/             成果血缘、版本、哈希及完整性管理
tools/                 计算器、文件、记忆、知识、历史、网络和媒体工具
interfaces/            CLI、交互接口和长任务进度监视
configs/               JSON 配置、管理规则与校验
checkpoints/           本地模型、后端和训练候选（不入 Git）
data/                  SQLite 数据库、知识和学习记录（本地）
workspace/             默认允许文件工具访问的目录
logs/                  本地运行日志
tests/                 自动化测试、模拟后端和显式真实模型测试
docs/                  V4.0 研发纲领及 V7.0 媒体方案实现对照与限制
main.py                统一入口
requirements*.txt      基础、推理、训练和多模态依赖说明
```

## 11. 配置重点

完整配置见 `configs/default.json`，路径均相对项目根目录解析。常用项：

| 配置 | 当前值/作用 |
|---|---|
| `agent_name` | `EvoMind` |
| `model_type` | `local_llama_server` |
| `local_context_size` | `16384`，不是无限 token |
| `max_context_size` | `40960`，当前配置上限；Qwen3.5 原生标称上下文更高，未在本机满配 |
| `max_output_tokens` | `2048`，仍须为提示预留空间 |
| `local_gpu_layers` | `-1`，交给新版后端自动适配显存 |
| `brain_fast_mode` | 短对话快速模式；模型可请求深度评审 |
| `fast_path_enabled` | 明确数学/简单意图减少重复推理 |
| `evolite_enabled` | 启用自研轻量神经路由 |
| `lazy_main_model` | 仅在需要时加载 9B 主模型；专业任务后不提前重启，媒体需要文本时确认已加载 |
| `watchdog_stall_seconds` | `120` 秒无可观察进展的处理阈值，不是总时长 |
| `max_cycle_repeats` | 同一失败签名最多重复 `2` 次 |
| `semantic_cache_enabled` | 绑定对话版本及证据的缓存 |
| `model_evaluation_mode` | `complex`，复杂任务复核；可选 `always`/`never` |
| `auto_reflection_enabled` | 失败后诊断和一次有限重试 |
| `allowed_directories` | `["workspace"]` |
| `confirm_file_overwrite` | 覆盖文件需确认 |
| `autonomous_training_enabled` | 新复核样本可通知候选训练 |
| `learning_auto_promote` | `false`，不自动把知识候选晋级为事实 |
| `tiered_context_enabled` | 热/温/冷分层上下文 |
| `artifact_database_path` | `data/artifacts.db` |
| `external_gateway_log_path` | `data/external_calls.jsonl` |
| `native_video_enabled` | `true`，按需加载本地 LTX，不在启动时预加载 |
| `video_generation_backend` | `native_ltx`；可改为 `storyboard` |
| `native_offload_mode` | `sequential`，按子模块在 CPU/GPU 间调度 |
| `native_inference_steps` | 固定 `8`，对应当前蒸馏检查点 |
| `native_width`、`native_height` | `768×448`，人物全身首帧及原生视频基准尺寸 |
| `video_output_fps` | `24`，本地插帧输出；`0` 关闭后处理 |
| `video_interpolation_backend` | `ffmpeg_mci`，不是 RIFE；`none` 禁用 |
| `media_style` | `pixel_art`，默认真实像素风大色块；可改为 `natural` |
| `media_pixel_palette` | `24` 色，可配置 4–64 色 |
| `media_pixel_block_size` | `4`，可配置 1–16 像素块 |
| `song_generate` | 歌词 → TTS → 音高/时间重塑 → 分轨合成乐器混音 |
| `media_model_context_size` | `4096`，媒体规划的临时上下文；卸载后恢复主模型配置 |
| `media_model_gpu_layers` | `16`，媒体规划临时 GPU 层数；`-1` 自动，资源充足时可调高 |
| `native_embeddings_directory` | `data/embeddings`，项目内提示与 CLAP 嵌入缓存 |
| `native_text_encoder_device` | `auto`，显存足够时逐层 GPU 编码，失败回退 CPU；可选 `cpu`/`cuda` |
| `code_execute_tests` | `true`，在受限本地进程实际运行 CLI 和 unittest；`false` 时明确 `not_run` |
| `code_validation_no_progress_seconds` | 测试无输出进展阈值 `60` 秒，不是任务总时限 |
| `code_output_directory` | `workspace/code`，所有生成项目仍受文件白名单限制 |
| `clap_model_path` | `checkpoints/clap-htsat-unfused`，本地音乐理解 |
| `music_model_path` | `checkpoints/stable-audio-open-small`，可选神经音频；当前未完整部署 |
| `debug`、`log_level` | CLI 调试和日志级别 |

配置损坏会警告并使用安全默认值；无效应答、数据库异常和文件不存在不会伪造成成功结果。

## 12. 测试与实际验证

### 常规测试

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

本轮常规回归：**共运行 285 项，261 项非跳过通过，24 项显式真实权重/资源测试按环境开关跳过，未发现失败项**。覆盖计算、记忆重启、文件越权、知识、异常恢复、多脑并行、真实任务图并行、模块启停、超时/取消、外部审批、Artifact 版本与哈希、缓存隔离、进度显示、媒体动作真实文件门禁、原生视频协议、分段 uint8 转换、VAE 进度、断点复用、媒体配置恢复及本地 CUDA 子进程环境。历史版本另已实际通过两段 LTX 生成、LTX→文本主模型显存交接、中文端到端视频任务及 peft 0.17 的真实 LoRA 训练与重载。

### 显式真实模型测试

```powershell
$env:LOCALAI_RUN_REAL_MODEL_TESTS="1"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.venv\Scripts\python.exe -m unittest tests.test_real_models.RealServerOfflineTests -v
.venv\Scripts\python.exe -m unittest tests.test_real_models.RealEvoLiteRouterTests -v
```

该测试在本轮使用默认 Qwen3.5-9B 真实通过，约 11.40 秒：加载本地服务并生成回答，只允许 `127.0.0.1`/`localhost`/`::1`，其他 socket 连接直接失败。它验证了默认文本模型链路不需要公网，但不代表所有可选网站、第三方包安装和未来外部适配器永远离线。可通过 `LOCALAI_TEST_SERVER_MODEL` 指定另一个本地 GGUF 文件进行对比。

其他真实模型/多媒体测试可用同一环境变量运行：

```powershell
.venv\Scripts\python.exe -m unittest tests.test_real_models -v
.venv\Scripts\python.exe -m unittest tests.test_real_multimodal -v
.venv\Scripts\python.exe -m unittest tests.test_real_narrative -v

# 本次新增：真实两段 LTX、GPU 资源交接和 LoRA 升级验证
$env:LOCALAI_RUN_NATIVE_VIDEO_TESTS="1"
.venv\Scripts\python.exe -m unittest tests.test_real_multimodal.RealNativeVideoTests -v
$env:LOCALAI_RUN_NATIVE_RESOURCE_TESTS="1"
.venv\Scripts\python.exe -m unittest tests.test_real_multimodal.NativeResourceTests -v
.venv\Scripts\python.exe -m unittest tests.test_real_models.RealLoRATrainingTests -v
```

原生视频测试使用独立的 `LOCALAI_RUN_NATIVE_VIDEO_TESTS`，资源交接使用 `LOCALAI_RUN_NATIVE_RESOURCE_TESTS`，不会随普通测试自动启动。需要完整本地权重，按顺序运行，不要并行争抢显存。

这些测试会真实加载模型、占用 GPU/内存，媒体测试耗时较长，因此默认跳过。此前版本已验证本地文本生成、真实 LoRA、图像/音频/视频理解和生成、分场叙事、末帧延续及长文本；本轮未重新执行所有重型媒体测试，不将历史结果冒充本轮全覆盖。

**离线验证范围**：完整中文原生视频任务显式关闭了联网检索与学习，父进程 socket 仅允许回环连接，真实生成成功。默认文本链路也通过了禁止非回环 socket 的测试。未关闭物理网卡，也未对所有第三方子进程实施系统级网络隔离，因此不声称完成操作系统级断网证明。已确认本地权重推理、T5 编码、TTS、文件、SQLite、Artifact 和任务历史不需要公网；依赖安装与权重下载是一次性部署行为，程序运行不会自动下载。

## 13. 尚未实现

- 人类级语言理解、意识、通用人工智能和生物大脑仿真。
- 从零自研并预训练的基础模型、自动模型融合和可靠架构自进化。
- 任意递归任务重构、整个运行任务的持久化断点恢复和硬实时抢占。
- 完整的独立实验进程沙箱、任意不可信代码自动执行及正式系统自修改；当前仅有受限代码验证器。
- 外部教师到未见任务泛化的完整能力内化闭环。
- 远程商业模型默认适配器、在线身份验证、云数据库和遥测。
- 向量数据库、本地向量语义检索及完整强化学习系统。
- 复杂 Word/PDF/Excel 原版排版与宏编辑、PPT 编辑转换、GUI/Unity/HTTP 服务端；基础 DOCX/PDF/XLSX/XLSM 已实现。
- 已完整部署的专用代码模型、Stable Audio 神经音乐、PixArt、RIFE 和 Real-ESRGAN；相关下载失败已如实记录。
- 商业级代码/图像/音乐/视频质量保证，以及任意输入、任意长度和任意复杂场景下的可靠生成。
- 任意编程语言的项目验证与完整操作系统级代码沙箱；当前仅开放 Python 标准库项目的受限验证。
- 原生连续高质量长视频、可靠多角色声纹及任意复杂内容的一致性保证。

上述目标保留在研发路线中，不会用硬编码答案、模拟训练或空壳模块冒充完成。
