"""Gemma 4 E2B 的 Per-Layer Embeddings。

`Gemma4PLE` 用 token ID 和已经缩放的主词嵌入构造所有层的输入。
`Gemma4PLELayer` 在每个 decoder 层的 MLP 残差之后注入本层向量。
例如，对索引为 i 的层，调用 `ple_layer(hidden_states, inputs[..., i, :])`。
"""

from collections.abc import Mapping
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .layers import Embedding, Linear, RMSNorm, gelu_tanh


class Gemma4PLE(nn.Module):
    """把 token ID 和主词嵌入映射至 [..., num_layers, ple_dim]。"""

    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        self.ple_dim = config["hidden_size_per_layer_input"]
        if self.ple_dim <= 0:
            raise ValueError("PLE requires a positive hidden_size_per_layer_input")
        self.num_layers = config["num_hidden_layers"]
        hidden_size = config["hidden_size"]
        width = self.num_layers * self.ple_dim
        self.embed_tokens_per_layer = Embedding(config["vocab_size_per_layer_input"], width)
        self.per_layer_model_projection = Linear(hidden_size, width, bias=False)
        self.per_layer_projection_norm = RMSNorm(self.ple_dim, config["rms_norm_eps"])
        self.embedding_scale = self.ple_dim**0.5
        self.projection_scale = hidden_size**-0.5

    def __call__(self, input_ids: mx.array, inputs_embeds: mx.array) -> mx.array:
        """inputs_embeds 是已乘以 sqrt(hidden_size) 的同一批主词嵌入。"""
        if input_ids.shape != inputs_embeds.shape[:-1]:
            raise ValueError("Token IDs and input embeddings must have the same token axes")
        shape = (*input_ids.shape, self.num_layers, self.ple_dim)

        lookup = self.embed_tokens_per_layer(input_ids)
        token_inputs = lookup * mx.array(self.embedding_scale, dtype=lookup.dtype)

        projected = self.per_layer_model_projection(inputs_embeds)
        projected = (projected.astype(mx.float32) * self.projection_scale).astype(projected.dtype)
        projected = self.per_layer_projection_norm(projected.reshape(shape))

        combined = projected + token_inputs.reshape(shape)
        return (combined.astype(mx.float32) * (2.0**-0.5)).astype(combined.dtype)


class Gemma4PLELayer(nn.Module):
    """对本层的 PLE 向量施加门控、投影和 RMSNorm，再加回残差。"""

    def __init__(self, config: Mapping[str, Any]):
        super().__init__()
        self.ple_dim = config["hidden_size_per_layer_input"]
        if self.ple_dim <= 0:
            raise ValueError("PLE requires a positive hidden_size_per_layer_input")
        activation = config["hidden_activation"]
        if activation != "gelu_pytorch_tanh":
            raise ValueError(f"Unsupported Gemma 4 E2B PLE activation: {activation}")
        hidden_size = config["hidden_size"]
        self.per_layer_input_gate = Linear(hidden_size, self.ple_dim, bias=False)
        self.per_layer_projection = Linear(self.ple_dim, hidden_size, bias=False)
        self.post_per_layer_input_norm = RMSNorm(hidden_size, config["rms_norm_eps"])

    def __call__(self, hidden_states: mx.array, per_layer_input: mx.array) -> mx.array:
        if per_layer_input.shape != (*hidden_states.shape[:-1], self.ple_dim):
            raise ValueError("Per-layer input must match the hidden states' token axes and PLE dimension")
        gate = gelu_tanh(self.per_layer_input_gate(hidden_states))
        projected = self.per_layer_projection(gate * per_layer_input)
        return hidden_states + self.post_per_layer_input_norm(projected)
