用于学习llm

## 本地文本对话

加载器根据模型目录的 `config.json` 自动识别 BF16 和 MLX affine 4-bit 权重。
使用已下载的 4-bit 模型启动终端对话：

```bash
.venv/bin/python -m gemma4_mlx ./gemma-4-e2b-it-4bit --greedy
```

使用 BF16 模型时，将目录参数改为 `./gemma-4-E2B-it`。

Gemma 4 E2B-it 的 `Q4_0` GGUF 可直接以单文件启动。配置、词表和采样默认值均从
GGUF 读取，推理使用 MLX。

```bash
.venv/bin/python -m gemma4_mlx ./gemma-4-E2B-it-Q4_0.gguf --greedy
```

## 推理实测

在 Apple M4（MLX 0.30.4）上，各模型使用同一 20-token 对话输入，各预热一次后
固定贪心生成 32 个 token。下表取三次测量的中位数。端到端速度包含 prefill，
生成速度只计后续 31 步解码。峰值是 MLX 推理期间的活跃内存，测量从加载和预热后开始。

| 权重 | 峰值活跃内存 | 端到端速度（token/s） | 生成速度（token/s） |
| --- | ---: | ---: | ---: |
| BF16 | 8.65 GiB | 18.6 | 19.1 |
| MLX 4-bit | 2.47 GiB | 53.8 | 57.7 |
| GGUF Q4_0 | 2.94 GiB | 37.7 | 39.4 |

用同一 GGUF 和相同 token ID 与 llama.cpp b12774 对照，三个输入的首个贪心 token
全部一致，候选 top-10 分别重合 10、9、10 个。
