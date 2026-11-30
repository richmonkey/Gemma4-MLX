"""Gemma 4 E2B 文本解码器的 GeGLU 前馈层。"""

from collections.abc import Mapping
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .layers import Linear, gelu_tanh


class Gemma4MLP(nn.Module):
    """用 text_config 和从零开始的 layer_idx 构造 MLP。

    输入和输出的最后一维均为 hidden_size。启用 Double-Wide 后，
    从配置的 K/V 共享起点开始将中间维度加倍。
    """

    def __init__(self, config: Mapping[str, Any], layer_idx: int):
        super().__init__()
        num_layers = config["num_hidden_layers"]
        if not 0 <= layer_idx < num_layers:
            raise IndexError(f"MLP layer index out of range: {layer_idx}")
        activation = config["hidden_activation"]
        if activation != "gelu_pytorch_tanh":
            raise ValueError(f"Unsupported Gemma 4 E2B MLP activation: {activation}")

        hidden_size = config["hidden_size"]
        self.intermediate_size = config["intermediate_size"]
        first_shared = num_layers - config["num_kv_shared_layers"]
        if config["use_double_wide_mlp"] and 0 < first_shared <= layer_idx:
            self.intermediate_size *= 2

        self.gate_proj = Linear(hidden_size, self.intermediate_size, bias=False)
        self.up_proj = Linear(hidden_size, self.intermediate_size, bias=False)
        self.down_proj = Linear(self.intermediate_size, hidden_size, bias=False)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        """用 tanh 近似的 GELU 激活 gate，再与 up 投影逐元素相乘。"""
        gate = self.gate_proj(hidden_states)
        return self.down_proj(gelu_tanh(gate) * self.up_proj(hidden_states))
