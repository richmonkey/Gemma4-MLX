"""Gemma 4 E2B 文本模型的局部和全局因果注意力。"""

from collections.abc import Mapping
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .layers import Linear, PartialRoPE, RMSNorm, RoPE


class Gemma4Attention(nn.Module):
    """将 [batch, tokens, hidden_size] 映射回相同形状。

    用 checkpoint 的 text_config 和从零开始的 layer_idx 构造。每层都可用
    自身的权重投影 K/V，也可以通过 key_values 接收同类注意力层的输出，例如
    `consumer(x, key_values=producer.project_kv(producer_input))`。
    """

    def __init__(self, config: Mapping[str, Any], layer_idx: int):
        super().__init__()
        layer_types = config["layer_types"]
        if not 0 <= layer_idx < len(layer_types):
            raise IndexError(f"Attention layer index out of range: {layer_idx}")

        self.layer_type = layer_types[layer_idx]
        if self.layer_type not in ("sliding_attention", "full_attention"):
            raise ValueError(f"Unsupported attention type: {self.layer_type}")

        is_local = self.layer_type == "sliding_attention"
        self.head_dim = config["head_dim"] if is_local else config["global_head_dim"]
        self.sliding_window = config["sliding_window"] if is_local else None
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError("Sliding window must be positive")

        self.num_heads = config["num_attention_heads"]
        self.num_kv_heads = config["num_key_value_heads"]
        if self.num_heads <= 0 or self.num_kv_heads <= 0 or self.num_heads % self.num_kv_heads:
            raise ValueError("Query heads must be a positive multiple of key/value heads")
        hidden_size = config["hidden_size"]
        bias = config["attention_bias"]
        eps = config["rms_norm_eps"]
        query_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        self.q_proj = Linear(hidden_size, query_size, bias=bias)
        self.k_proj = Linear(hidden_size, kv_size, bias=bias)
        self.v_proj = Linear(hidden_size, kv_size, bias=bias)
        self.o_proj = Linear(query_size, hidden_size, bias=bias)
        self.q_norm = RMSNorm(self.head_dim, eps)
        self.k_norm = RMSNorm(self.head_dim, eps)
        self.v_norm = RMSNorm(self.head_dim, eps, with_scale=False)

        rope = config["rope_parameters"][self.layer_type]
        if rope["rope_type"] == "default":
            self.rope = RoPE(self.head_dim, base=rope["rope_theta"])
        elif rope["rope_type"] == "proportional":
            self.rope = PartialRoPE(
                self.head_dim, rope["partial_rotary_factor"], base=rope["rope_theta"]
            )
        else:
            raise ValueError(f"Unsupported RoPE type: {rope['rope_type']}")

    def _split_heads(self, x: mx.array, heads: int) -> mx.array:
        batch, length, _ = x.shape
        return x.reshape(batch, length, heads, self.head_dim).transpose(0, 2, 1, 3)

    def _apply_rope(self, x: mx.array, offset: int | mx.array) -> mx.array:
        if x.shape[0] > 1:
            offsets = mx.array(offset) if isinstance(offset, int) else offset
            if offsets.ndim == 0:
                # Give the Metal kernel an explicit offset for every batch row.
                offset = mx.contiguous(mx.broadcast_to(offsets, (x.shape[0],)))
        return self.rope(x, offset=offset)

    def project_kv(
        self, hidden_states: mx.array, *, offset: int | mx.array = 0
    ) -> tuple[mx.array, mx.array]:
        """返回 [batch, kv_heads, tokens, head_dim] 的 K 和 V，K 已应用 RoPE。"""
        keys = self._split_heads(self.k_proj(hidden_states), self.num_kv_heads)
        values = self._split_heads(self.v_proj(hidden_states), self.num_kv_heads)
        return self._apply_rope(self.k_norm(keys), offset), self.v_norm(values)

    def _attention_mask(self, query_length: int, key_length: int) -> mx.array | str | None:
        if self.sliding_window is None or key_length <= self.sliding_window:
            return "causal" if query_length > 1 else None
        key_positions = mx.arange(key_length)
        query_positions = key_positions[-query_length:, None]
        distance = query_positions - key_positions
        return (distance >= 0) & (distance < self.sliding_window)

    def __call__(
        self,
        hidden_states: mx.array,
        *,
        offset: int | mx.array = 0,
        key_values: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        """计算一个连续查询片段，offset 指定首个查询的绝对位置。

        若传入已投影的 K/V，最后一个 key 须与最后一个 query 对齐，
        其余 key 按位置连续排列。本模块的滑动窗口包含查询 token 自身。
        """
        batch, length, _ = hidden_states.shape
        if length == 0:
            raise ValueError("Attention requires at least one query token")
        if key_values is None:
            key_values = self.project_kv(hidden_states, offset=offset)
        keys, values = key_values
        if (
            keys.ndim != 4
            or keys.shape != values.shape
            or keys.shape[:2] != (batch, self.num_kv_heads)
            or keys.shape[-1] != self.head_dim
        ):
            raise ValueError("Expected matching K/V shapes [batch, kv_heads, tokens, head_dim]")
        key_length = keys.shape[-2]
        if key_length < length:
            raise ValueError("K/V must contain at least as many positions as the query")

        queries = self._split_heads(self.q_proj(hidden_states), self.num_heads)
        queries = self._apply_rope(self.q_norm(queries), offset)
        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=1.0, mask=self._attention_mask(length, key_length)
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(output)
