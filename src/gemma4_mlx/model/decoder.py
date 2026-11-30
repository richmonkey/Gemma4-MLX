"""Gemma 4 E2B 文本解码器的单层实现。"""

from collections.abc import Mapping
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .attention import Gemma4Attention
from .layers import RMSNorm
from .mlp import Gemma4MLP
from .ple import Gemma4PLELayer


class Gemma4DecoderLayer(nn.Module):
    """组合 Attention、MLP 和 PLE，最后乘 checkpoint 中的 layer_scalar。

    用 text_config 和从零开始的 layer_idx 构造。hidden_states 的形状为
    [batch, tokens, hidden_size]，per_layer_input 是全局 PLE 输出中本层的
    [batch, tokens, hidden_size_per_layer_input] 切片。
    """

    def __init__(self, config: Mapping[str, Any], layer_idx: int):
        super().__init__()
        hidden_size = config["hidden_size"]
        eps = config["rms_norm_eps"]
        self.input_layernorm = RMSNorm(hidden_size, eps)
        self.self_attn = Gemma4Attention(config, layer_idx)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps)
        self.pre_feedforward_layernorm = RMSNorm(hidden_size, eps)
        self.mlp = Gemma4MLP(config, layer_idx)
        self.post_feedforward_layernorm = RMSNorm(hidden_size, eps)
        self.ple = Gemma4PLELayer(config)

        self.layer_scalar = mx.ones((1,))
        self.freeze(keys="layer_scalar", recurse=False)

    def project_kv(
        self, hidden_states: mx.array, *, offset: int | mx.array = 0
    ) -> tuple[mx.array, mx.array]:
        """从本层的输入生成可复用 K/V，先应用 Attention 的输入归一化。"""
        return self.self_attn.project_kv(self.input_layernorm(hidden_states), offset=offset)

    def __call__(
        self,
        hidden_states: mx.array,
        per_layer_input: mx.array,
        *,
        offset: int | mx.array = 0,
        key_values: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        """依次完成 Attention 残差、MLP 残差、PLE 残差和层缩放。

        offset 是首个查询的位置。key_values 可传入已投影且与查询末尾对齐的 K/V。
        """
        attention = self.self_attn(
            self.input_layernorm(hidden_states), offset=offset, key_values=key_values
        )
        hidden_states = hidden_states + self.post_attention_layernorm(attention)

        feedforward = self.mlp(self.pre_feedforward_layernorm(hidden_states))
        hidden_states = hidden_states + self.post_feedforward_layernorm(feedforward)

        hidden_states = self.ple(hidden_states, per_layer_input)
        return (hidden_states * self.layer_scalar).astype(hidden_states.dtype)
