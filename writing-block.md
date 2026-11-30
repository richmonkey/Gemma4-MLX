# Gemma 4 E2B 纯 MLX 推理引擎开发计划

**项目名称：** Gemma4-MLX

**项目目标：** 使用 Python + MLX 从零实现 Gemma 4 E2B 的纯文本推理引擎，不依赖现有的大语言模型推理框架。

**文档版本：** 1.0

---

# 1. 项目目标

开发一个可以在 Apple Silicon Mac 上运行 Gemma 4 E2B 模型的 Python 推理程序。

整个项目只使用：

- Python 标准库
- MLX
- Hugging Face `tokenizers`（Tokenizer，选型见阶段一验收记录）

不使用以下模型框架：

- mlx-lm
- mlx-vlm
- Transformers
- PyTorch
- TensorFlow

不依赖其他 LLM Runtime。

## 1.1 第一阶段功能范围

必须实现：

1. 加载 Gemma 4 E2B 模型配置。
2. 加载 Safetensors 模型权重。
3. 实现 Gemma 4 E2B 网络结构。
4. 实现 Tokenizer。
5. 实现 Chat Template。
6. 实现模型 Forward。
7. 实现 KV Cache。
8. 实现自回归文本生成。
9. 实现 Greedy、Temperature、Top-K、Top-P 采样。
10. 支持多轮对话。
11. 支持流式文本输出。

## 1.2 暂不实现的功能

第一阶段不考虑：

- 图片理解。
- 音频理解和生成。
- 视频理解。
- MoE 模型。
- 模型训练和微调。
- HTTP 推理服务。
- 多模型管理。
- 分布式推理。
- 量化推理。

这些功能可以在基础推理引擎完成后逐步增加。

# 2. 模型选择

第一阶段使用：

**google/gemma-4-E2B-it**

选择 Instruction Tuned 版本，而不是 Base 版本。

原因：

- 已经经过指令微调。
- 支持 System、User、Assistant 对话角色。
- 支持原生 Thinking 模式。
- 可以直接用于构建对话程序。

官方模型地址：

https://huggingface.co/google/gemma-4-E2B-it

## 2.1 模型基本结构

Gemma 4 E2B 的主要配置：

| 参数 | 配置 |
|---|---|
| 有效参数量 | 2.3B |
| 包含 Embedding 的总参数量 | 约 5.1B |
| Hidden Size | 1536 |
| Decoder Layers | 35 |
| Vocabulary Size | 262144 |
| Sliding Window | 512 |
| Context Length | 128K |
| Attention Heads | 8 |
| Key/Value Heads | 1 |
| KV Shared Layers | 20 |
| RMSNorm Epsilon | 1e-6 |
| 权重精度 | BF16（第一阶段） |

E2B 使用 Per-Layer Embeddings（PLE），不能将它简单地当成普通的 Decoder-only Transformer。

另外还需要实现：

- Local / Global Attention。
- GQA。
- Proportional RoPE（p-RoPE）。
- Cross-Layer KV Sharing。
- Double-Wide MLP。
- Final Logit Softcapping。
- Tied Word Embeddings。

具体参数必须以实际下载的 `config.json` 为准，不要在代码中重复硬编码。

参考：

https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json

# 3. 技术架构

整体架构：

```text
Gemma4-MLX
│
├── Application
│   ├── Chat
│   └── CLI
│
├── Runtime
│   ├── Model Loader
│   ├── Tokenizer
│   ├── Chat Template
│   ├── Generation
│   ├── Sampling
│   └── KV Cache
│
├── Model
│   ├── Gemma4Model
│   ├── Gemma4DecoderLayer
│   ├── Gemma4Attention
│   ├── Gemma4MLP
│   ├── Gemma4PLE
│   └── Embeddings
│
├── Layers
│   ├── RMSNorm
│   ├── RoPE
│   ├── Linear
│   ├── Embedding
│   └── Attention
│
└── MLX
    ├── MLX Core
    └── MLX NN
```

所有模型计算均通过 MLX 完成。

Tokenizer 和 Chat Template 只负责输入输出处理，不参与模型计算。

# 4. 项目目录结构

```text
gemma4-mlx/
│
├── README.md
├── pyproject.toml
│
├── models/
│   └── gemma4-e2b-it/
│       ├── config.json
│       ├── model.safetensors
│       ├── tokenizer.model
│       └── generation_config.json
│
├── src/
│   └── gemma4_mlx/
│       │
│       ├── __init__.py
│       │
│       ├── config.py
│       ├── weights.py
│       ├── tokenizer.py
│       ├── chat_template.py
│       │
│       ├── model/
│       │   ├── __init__.py
│       │   ├── gemma4.py
│       │   ├── decoder.py
│       │   ├── attention.py
│       │   ├── mlp.py
│       │   ├── embeddings.py
│       │   ├── ple.py
│       │   └── layers.py
│       │
│       ├── cache.py
│       ├── sampling.py
│       ├── generation.py
│       └── runtime.py
│
├── tests/
│   ├── test_tokenizer.py
│   ├── test_config.py
│   ├── test_weights.py
│   ├── test_layers.py
│   ├── test_attention.py
│   ├── test_model.py
│   ├── test_cache.py
│   └── test_generation.py
│
├── examples/
│   ├── simple_generate.py
│   └── chat.py
│
└── benchmarks/
    ├── benchmark_prefill.py
    └── benchmark_generation.py
```

说明：

- `config.py`：读取并解析 Gemma 4 配置。
- `weights.py`：加载 Safetensors、映射权重名称。
- `tokenizer.py`：读取官方 `tokenizer.json`，封装编码和解码。
- `chat_template.py`：实现 Gemma 4 对话格式。
- `model/`：实现完整的 Gemma 4 Text Decoder。
- `cache.py`：实现 KV Cache。
- `sampling.py`：实现采样算法。
- `generation.py`：实现自回归生成。
- `runtime.py`：统一管理模型、Tokenizer 和推理过程。

模型文件不提交到 Git。

# 5. 分阶段开发计划

## 阶段一：环境和模型文件准备

目标：建立可以独立运行 MLX 的开发环境，确认模型文件和 Tokenizer 资源。

### 任务

1. 创建 Python 虚拟环境。
2. 安装 MLX。
3. 安装 SentencePiece。
4. 下载 Gemma 4 E2B-it 模型。
5. 检查 Safetensors 文件。
6. 读取 config.json。
7. 检查模型参数名称和形状。
8. 确认 Tokenizer 文件格式。

依赖：

```bash
pip install mlx sentencepiece
```

模型文件：

https://huggingface.co/google/gemma-4-E2B-it

### Tokenizer 特别处理

Gemma 4 的官方 Hugging Face 模型仓库当前提供 tokenizer.json，而不是 tokenizer.model。

必须首先确认是否存在与该模型匹配的 SentencePiece 原始模型文件。

如果可以取得，则使用 SentencePiece。

如果不能取得，需要在项目开始前决定是否允许额外使用 tokenizers 库读取 tokenizer.json。

不能使用不兼容的 SentencePiece 模型，也不能自行重新训练一个 Tokenizer 来替代原模型。

### 验收标准

- MLX 可以正常使用 Apple GPU。
- 可以读取模型配置。
- 可以使用 mx.load 读取 Safetensors。
- 能够列出模型所有权重的名称、形状和数据类型。
- Tokenizer 的来源和文件格式已经确认。

### 阶段一验收记录

- 复用项目的 `.venv`（Python 3.10.19）。从本地缓存安装了 `mlx==0.30.4`、`mlx-metal==0.30.4` 和 `sentencepiece==0.2.1`，`pip check` 通过。Apple GPU 实际执行了求和并返回 28。GPU 检查在沙箱外通过，命令沙箱内的 Metal 初始化失败。
- 本地模型目录为 `gemma-4-E2B-it/`，上游版本为 `4adf15748de9e1a0097b6274cee9c15836c41c37`。权重文件大小为 10,246,621,918 字节，SHA-256 为 `2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550`，与该版本的 Git LFS 指针一致。[官方模型仓库](https://huggingface.co/google/gemma-4-E2B-it/tree/main)
- 实际 `text_config` 为 35 层、隐藏维度 1536、词表大小 262144、滑动窗口 512、最长上下文 131072、KV 共享层数 20。 `generation_config.json` 的结束 Token ID 为 `[1, 106, 50]`。
- `mx.load` 打开了完整权重文件，2,011 个张量的名称、形状和数据类型逐项与文件头一致，均为 BF16。其中 600 个位于 `model.language_model`。已实际读取一个词嵌入标量。完整结果见 [权重清单](phase-1-weights.tsv)。
- 官方 checkpoint 的 `tokenizer.json` 使用 BPE，启用了字节回退，包含 262,144 个词表条目和 514,639 条合并规则。下载并使用 SentencePiece 打开了 Google DeepMind 代码所引用的原始文件 `tokenizer_gemma4.model`。逐 ID 对照发现 3,261 个词表条目不同，且原始文件对 `CYCLONEDB` 编码为 `[192703]`，当前 checkpoint 的 JSON 编码为 `[137183, 183870]`。特殊 Token `<|video|>` 在 JSON 中编码为 `[258884]`，原始文件将它拆成 4 个 Token。[DeepMind 原始文件引用](https://github.com/google-deepmind/gemma/blob/main/gemma/gm/text/_tokenizer.py) [官方 checkpoint 修复记录](https://huggingface.co/google/gemma-4-E2B-it/discussions/51)
- 阶段二采用 Hugging Face 的 `tokenizers` 读取 checkpoint 自带的 `tokenizer.json`。阶段一在临时进程中使用了本地缓存的 `tokenizers` 来对照编码结果。

在可访问 Apple GPU 的本机终端重新生成清单：

```bash
.venv/bin/python inspect_checkpoint.py > phase-1-weights.tsv
```

## 阶段二：实现 Tokenizer 和 Chat Template

目标：完成文本与 Token ID 之间的转换。

### 任务一：Tokenizer

使用阶段一确认的 Hugging Face `tokenizers` 后端，直接读取同一 checkpoint 的 `tokenizer.json`。

```python
class GemmaTokenizer:

    def __init__(self, model_path):
        pass

    def encode(self, text):
        pass

    def decode(self, token_ids):
        pass

    def get_special_token_id(self, token):
        pass
```

需要支持：

- UTF-8。
- 中文和英文。
- 多语言文本。
- 空格和换行。
- 特殊 Token。
- 增量 Decode。

必须保证 Token ID 与官方模型一致。

已实现 [GemmaTokenizer](src/gemma4_mlx/tokenizer.py)。`encode` 编码原始文本和文本中显式出现的特殊 Token，由调用方提供需要的 BOS 等标记。`decode` 和 `decode_stream` 默认保留特殊 Token，传入 `skip_special_tokens=True` 可跳过它们。空白和 Unicode 转换遵循官方词表和解码规则，例如字面字符 `▁` 解码为空格。

```bash
.venv/bin/python -m pip install -e .
.venv/bin/python -m unittest discover -s tests -v
```

```python
from gemma4_mlx import GemmaTokenizer

tokenizer = GemmaTokenizer("gemma-4-E2B-it")
ids = tokenizer.encode("你好，世界！")
text = tokenizer.decode(ids)
for chunk in tokenizer.decode_stream(ids):
    print(chunk, end="", flush=True)
```

### 任务二：Chat Template

实现 Gemma 4 Instruction Tuned 使用的对话格式。

支持：

- system
- user
- assistant
- 多轮对话
- Thinking 模式
- Assistant 回答结束标记

第一阶段不实现 Tool Calling。

Chat Template 应使用纯 Python 实现，不需要引入 Jinja2。

参考模型仓库中的 chat_template.jinja，按照其实际格式实现。

已实现 [apply_chat_template](src/gemma4_mlx/chat_template.py)。默认渲染完整对话，并以 `<turn|>\n` 结束已完成的轮次。传入 `add_generation_prompt=True` 可追加一个开放的模型轮次。传入 `enable_thinking=True` 会在 system 轮次开头加入 `<|think|>`。历史助手的推理与最近一条 user 消息之后的推理按官方模板处理。

```python
from gemma4_mlx import GemmaTokenizer, apply_chat_template

messages = [
    {"role": "system", "content": "请简短回答。"},
    {"role": "user", "content": "解释一下什么是 Transformer。"},
]
prompt = apply_chat_template(messages, add_generation_prompt=True, enable_thinking=True)
token_ids = GemmaTokenizer("gemma-4-E2B-it").encode(prompt)
```

### 验收标准

- 常见中文和英文文本能够正确编码。
- Decode 能够正确还原文本。
- 特殊 Token 的 ID 与参考结果一致。
- Chat Template 输出符合官方格式。
- 多轮对话的 Token 序列正确。

## 阶段三：实现 MLX 基础网络层

目标：使用 MLX 实现 Gemma 4 所需要的基础计算组件。

所有组件使用 mlx.nn.Module 或 MLX Core 实现。

### 任务一：基础 Layer

实现：

- Linear
- Embedding
- RMSNorm
- 无可学习参数的 RMSNorm 变体
- RoPE
- Partial RoPE

### 任务二：Attention

实现：

- Query Projection
- Key Projection
- Value Projection
- Output Projection
- Q/K Norm
- Grouped Query Attention
- Scaled Dot Product Attention
- Causal Mask
- Sliding Window Mask
- Global Attention
- Proportional RoPE

### 任务三：MLP

实现 Gemma 4 使用的 Gated MLP。

需要考虑：

- Gate Projection
- Up Projection
- GeGLU 激活
- Down Projection
- Double-Wide MLP

### 任务四：PLE

实现 Per-Layer Embeddings。

包括：

- Per-Layer Embedding Table
- Per-Layer Model Projection
- Per-Layer Input Gate
- Per-Layer Projection
- 对应的 RMSNorm
- 残差连接

PLE 是 E2B 的重要组成部分，不能省略。

### 验收标准

每个 Layer 都需要独立的单元测试。

至少验证：

- 输入输出 Shape。
- 数据类型。
- 数值正确性。
- 梯度不属于第一阶段要求。

Attention 必须单独测试 Local 和 Global 两种模式。

## 阶段四：实现完整 Gemma 4 Decoder

目标：将各个基础 Layer 组合成完整模型。

### 任务一：Gemma4DecoderLayer

按照官方模型结构实现：

```text
Gemma4DecoderLayer
│
├── Input LayerNorm
│
├── Self Attention
│   ├── Q Projection
│   ├── K Projection
│   ├── V Projection
│   ├── RoPE
│   └── Output Projection
│
├── Post Attention LayerNorm
│
├── Residual
│
├── Pre FeedForward LayerNorm
│
├── MLP
│
├── Post FeedForward LayerNorm
│
├── Residual
│
└── PLE Input Processing
```

注意：

实际代码必须根据官方模型的残差、Norm 和 PLE 执行顺序实现，不能仅根据上述示意图推断。

### 任务二：Gemma4Model

实现：

- Token Embedding。
- PLE Embedding。
- 35 个 Decoder Layers。
- Final RMSNorm。
- LM Head。
- Tied Word Embeddings。
- Final Logit Softcapping。

### 任务三：权重加载

实现权重名称映射：

```python
class GemmaWeightsLoader:

    def load(self, model_path):
        pass

    def map_weights(self, weights):
        pass

    def validate_weights(self, model, weights):
        pass
```

需要处理：

- Safetensors 文件加载。
- 多文件权重加载。
- 参数名称映射。
- 权重形状检查。
- BF16 数据类型。
- Tied Embedding。
- 缺失权重检查。

通过 `Gemma4Model.from_pretrained` 读取本地配置和权重。目录中有
`model.safetensors.index.json` 时按索引加载各分片，否则读取
`model.safetensors`。也可以直接传入其中一个文件，配置仍从同目录读取。

```python
import mlx.core as mx
from gemma4_mlx import GemmaTokenizer
from gemma4_mlx.model.gemma4 import Gemma4Model

checkpoint = "gemma-4-E2B-it"
model = Gemma4Model.from_pretrained(checkpoint)
tokenizer = GemmaTokenizer(checkpoint)
ids = mx.array([tokenizer.encode("<bos>你好")])
logits = model(ids)
```

### 验收标准

- 所有模型权重都能正确加载。
- 不允许出现未解释的 Missing Weights。
- 不允许出现 Shape Mismatch。
- 模型 Forward 可以正常执行。
- 输出 Tensor 的最后一维等于 Vocabulary Size。

## 阶段五：实现 KV Cache 和文本生成

目标：完成真正可用的自回归推理。

### 任务一：KV Cache

实现：

- Prefill Cache。
- Decode Cache。
- Local Attention Cache。
- Global Attention Cache。
- Cross-Layer KV Sharing。
- Cache Position。
- Cache 清理。

需要特别处理 Gemma 4 E2B 的 20 个 KV Shared Layers。

Local Attention 需要限制历史缓存窗口为 512 tokens。

Global Attention 则需要保留完整上下文所需的 KV 信息。

通过 `model.make_cache()` 为每个会话创建缓存。首次传入完整 Prompt，后续
只传入新增 token。`cache.position` 是下一 token 的绝对位置，
`cache.layer_lengths` 给出每个实际存储层的有效长度。`cache.clear()`
清除会话状态，可用同一个实例开始新会话。

```python
cache = model.make_cache()
logits = model(prompt_ids, cache=cache, logits_to_keep=1)
logits = model(next_ids, cache=cache, logits_to_keep=1)
cache.clear()
```

### 任务二：Prefill

第一次推理时：

1. 输入完整 Prompt。
2. 计算 Token Embedding。
3. 计算 PLE。
4. 执行完整 Decoder。
5. 初始化 KV Cache。
6. 获取最后一个 Token 的 Logits。

### 任务三：Decode

后续每次生成：

1. 输入上一个 Token。
2. 使用已有 KV Cache。
3. 执行增量 Forward。
4. 获取下一个 Token 的 Logits。
5. 执行 Sampling。
6. 更新 KV Cache。

不能每次生成 Token 都重新计算整个 Prompt。

### 任务四：Sampling

实现：

- Greedy Sampling。
- Temperature。
- Top-K。
- Top-P。

### 任务五：停止条件

支持：

- EOS Token。
- EOT Token。
- generation_config.json 中定义的其他结束 Token。
- max_new_tokens。

`GemmaModel.from_pretrained` 加载模型、Tokenizer 和生成设置。`generate`
续写原始 Prompt，`chat` 和 `stream_chat` 通过官方格式渲染累计消息。
每次生成都创建独立缓存，先执行一次 prefill，随后每步只传入上一个生成 token。
默认使用 `generation_config.json` 的采样设置，传入 `temperature=0`
切换为 Greedy。自定义 `seed` 可复现同一组采样设置下的输出。

```python
from gemma4_mlx import GemmaModel

model = GemmaModel.from_pretrained("gemma-4-E2B-it")
messages = [{"role": "user", "content": "请用一句话介绍 Transformer。"}]
for chunk in model.stream_chat(messages, temperature=0, max_new_tokens=128):
    print(chunk, end="", flush=True)
```

### 验收标准

- 可以生成完整文本。
- 可以连续生成多个 Token。
- KV Cache 能正确更新。
- Local Attention 不会无限增长缓存。
- 多轮生成不会发生缓存串扰。
- Greedy Sampling 具有确定性。

## 阶段六：模型验证和性能优化

目标：验证自实现模型与官方 Gemma 4 模型的推理一致性。

### 任务一：模型数值验证

准备固定测试输入：

- 简单英文。
- 中文问题。
- 数学问题。
- 长文本。
- 多轮对话。

比较：

1. Tokenizer 输出。
2. Embedding 输出。
3. 单层 Decoder 输出。
4. 最终 Logits。
5. Greedy 生成结果。

BF16 模式下允许存在合理的浮点误差，但不能出现明显的数值偏差。

### 任务二：性能测试

分别测试：

- 模型加载时间。
- Prefill 时间。
- 首 Token 延迟。
- Decode Token/s。
- Peak Memory。
- KV Cache Memory。

### 任务三：性能优化

在正确性验证完成后再考虑：

- MLX Compile。
- Fused Operations。
- 减少不必要的 Tensor Copy。
- 内存复用。
- KV Cache 优化。
- 量化权重。

### 验收标准

- 固定测试集可以稳定运行。
- Logits 与参考模型保持合理一致。
- 长文本不会因为 Cache 错误导致异常。
- 能够输出完整的性能统计。

# 6. 最终 API 设计

最终希望提供简单的 Python 接口。

```python
from gemma4_mlx import GemmaModel

model = GemmaModel.from_pretrained(
    "models/gemma4-e2b-it"
)

response = model.generate(
    "解释一下什么是 Transformer",
    max_new_tokens=1024,
)

print(response)
```

多轮对话：

```python
from gemma4_mlx import GemmaModel

model = GemmaModel.from_pretrained(
    "models/gemma4-e2b-it"
)

messages = [
    {
        "role": "system",
        "content": "你是一个专业的数学老师"
    },
    {
        "role": "user",
        "content": "解释一下椭圆的定义"
    }
]

response = model.chat(messages)

print(response)
```

流式输出：

```python
for chunk in model.stream_chat(messages):
    print(chunk, end="", flush=True)
```

API 内部不能依赖其他 LLM Runtime。

# 7. 开发顺序和里程碑

建议按照以下顺序开发：

| 里程碑 | 内容 | 完成标志 |
|---|---|---|
| M1 | 环境、模型文件、Tokenizer | 文本可以转换为正确 Token ID |
| M2 | 基础 MLX Layer | 所有基础组件测试通过 |
| M3 | Gemma 4 Decoder | 单次 Forward 正常 |
| M4 | 权重加载 | 完整 BF16 模型加载成功 |
| M5 | KV Cache | Prefill 和 Decode 正常 |
| M6 | Generation | 可以完成文本生成 |
| M7 | 验证与优化 | 通过参考模型对比测试 |

初步估计：

- 有 MLX 和 Transformer 开发经验：约 2～4 周。
- 如果需要从头研究 Gemma 4 的内部实现：可能需要更长时间。

这里的时间是开发估算，不是保证。

# 8. 风险和注意事项

## 8.1 Tokenizer 兼容性

这是项目启动阶段最重要的风险。

官方 Hugging Face 仓库提供 tokenizer.json，不应假设一定存在 tokenizer.model。

必须确认 SentencePiece 文件与模型词表和特殊 Token 完全匹配。

## 8.2 PLE 实现错误

PLE 不只是额外的 Embedding。

它涉及每一层的输入、Gate、Projection 和 Norm。

遗漏 PLE 或者计算顺序不正确，会导致最终 Logits 出现明显偏差。

## 8.3 KV Cache 共享

E2B 有跨层 KV Sharing 机制。

不能简单地为 35 个 Layer 分别建立完全独立的 KV Cache。

必须按照模型配置建立正确的共享关系。

## 8.4 Attention 实现

Local 和 Global Attention 使用不同的 RoPE 配置。

尤其是 Global Attention 使用 Proportional RoPE。

不能使用一个普通 RoPE 实现处理所有 Attention Layer。

## 8.5 内存问题

官方 BF16 模型权重文件约 10.2GB。

此外还需要预留：

- Python Runtime。
- MLX 临时计算内存。
- KV Cache。
- 输入和输出 Tensor。

建议使用 24GB 或更大统一内存的 Mac 作为初始开发环境。16GB 机器可能面临内存压力。

## 8.6 量化问题

第一阶段不实现量化。

先保证 BF16 模型的完整推理正确性，再研究 MLX 的量化计算和量化权重加载。

# 9. 第一阶段最终交付物

最终交付：

1. 完整的 Python 项目。
2. Gemma 4 E2B 模型配置解析。
3. Safetensors 权重加载器。
4. Gemma 4 E2B 网络结构实现。
5. Tokenizer。
6. Chat Template。
7. KV Cache。
8. Sampling。
9. 自回归生成引擎。
10. 多轮对话 CLI。
11. 单元测试。
12. 性能测试程序。
13. README.md。

**最终验收标准：**

在不安装 mlx-lm、mlx-vlm、transformers、torch 的情况下，仅通过 MLX 和已经确认兼容的 Tokenizer 依赖，就可以在 Apple Silicon Mac 上加载 Gemma 4 E2B-it BF16 模型，并完成多轮文本对话。

---

# 10. 参考资料

1. Gemma 4 E2B-it 模型：
   https://huggingface.co/google/gemma-4-E2B-it

2. Gemma 4 官方模型配置：
   https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json

3. Gemma 4 官方模型结构说明：
   https://github.com/google-gemma/docs/blob/main/docs/tutorials/visual-guides/gemma-4.md

4. MLX 官方 Python 文档：
   https://ml-explore.github.io/mlx/build/html/python/index.html

5. MLX Safetensors 加载：
   https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.load.html

6. MLX NN Module：
   https://ml-explore.github.io/mlx/build/html/python/nn/index.html

7. SentencePiece：
   https://github.com/google/sentencepiece
